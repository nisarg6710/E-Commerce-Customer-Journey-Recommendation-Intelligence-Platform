# Databricks notebook source
## inspect the recommendation table

from pyspark.sql import functions as F

tables_to_inspect = [
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations",
    "ecommerce_intelligence.gold.product_popularity_train_oct2019",
    "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.recommendation_baseline_evaluation",
    "ecommerce_intelligence.gold.sequential_recommendation_evaluation"
]

for table_name in tables_to_inspect:
    print("\n" + "=" * 80)
    print("TABLE:", table_name)

    df = spark.table(table_name)

    print("SCHEMA:")
    df.printSchema()

    print("ROW COUNT:", df.count())

    print("SAMPLE:")
    df.show(5, truncate=False)


# COMMAND ----------

## 2. Locate training co-occurence table

# List tables in the Gold schema and identify recommendation artifacts.
gold_tables = spark.sql(
    "SHOW TABLES IN ecommerce_intelligence.gold"
)

display(
    gold_tables.filter(
        F.lower(F.col("tableName")).contains("recommend")
        | F.lower(F.col("tableName")).contains("cooccurrence")
        | F.lower(F.col("tableName")).contains("popularity")
    )
)


# COMMAND ----------

## 3. Rebuild training only co-occurence recommendations

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

TRAIN_END = "2019-10-25"

# Training-period product views only.
training_views = (
    events_df
    .filter(
        (F.col("event_type") == "view")
        & (F.col("event_time") < F.to_timestamp(F.lit(TRAIN_END)))
        & F.col("derived_session_id").isNotNull()
        & F.col("product_id").isNotNull()
        & F.col("event_time").isNotNull()
    )
    .select(
        "derived_session_id",
        "event_time",
        "product_id"
    )
)

# Retain the first 20 distinct products viewed in each session.
first_product_window = (
    Window
    .partitionBy("derived_session_id", "product_id")
    .orderBy("event_time", "product_id")
)

distinct_session_products = (
    training_views
    .withColumn("product_rn", F.row_number().over(first_product_window))
    .filter(F.col("product_rn") == 1)
    .drop("product_rn")
)

session_product_window = (
    Window
    .partitionBy("derived_session_id")
    .orderBy("event_time", "product_id")
)

capped_session_products = (
    distinct_session_products
    .withColumn(
        "session_product_rank",
        F.row_number().over(session_product_window)
    )
    .filter(F.col("session_product_rank") <= 20)
    .select("derived_session_id", "product_id")
)

print("Training session-product rows:", capped_session_products.count())

# Generate unordered pairs once per session, then count supporting sessions.
left = capped_session_products.alias("l")
right = capped_session_products.alias("r")

session_pairs = (
    left.join(
        right,
        (F.col("l.derived_session_id") == F.col("r.derived_session_id"))
        & (F.col("l.product_id") < F.col("r.product_id")),
        "inner"
    )
    .select(
        F.col("l.derived_session_id").alias("derived_session_id"),
        F.col("l.product_id").alias("product_a"),
        F.col("r.product_id").alias("product_b")
    )
)

pair_support = (
    session_pairs
    .groupBy("product_a", "product_b")
    .agg(F.countDistinct("derived_session_id").alias("cooccurrence_sessions"))
    .filter(F.col("cooccurrence_sessions") >= 3)
)

print("Supported unordered pairs:", pair_support.count())

# Make recommendations bidirectional.
directed_cooccurrence = (
    pair_support.select(
        F.col("product_a").alias("source_product_id"),
        F.col("product_b").alias("recommended_product_id"),
        "cooccurrence_sessions"
    )
    .unionByName(
        pair_support.select(
            F.col("product_b").alias("source_product_id"),
            F.col("product_a").alias("recommended_product_id"),
            "cooccurrence_sessions"
        )
    )
)

cooccurrence_rank_window = (
    Window
    .partitionBy("source_product_id")
    .orderBy(
        F.desc("cooccurrence_sessions"),
        F.asc("recommended_product_id")
    )
)

training_cooccurrence_recommendations = (
    directed_cooccurrence
    .withColumn(
        "recommendation_rank",
        F.row_number().over(cooccurrence_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
)

cooccurrence_train_table = (
    "ecommerce_intelligence.gold."
    "product_cooccurrence_recommendations_train_oct2019"
)

(
    training_cooccurrence_recommendations
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(cooccurrence_train_table)
)

print("Saved:", cooccurrence_train_table)
print("=== TRAINING CO-OCCURRENCE SUMMARY ===")
spark.table(cooccurrence_train_table).agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("source_product_id").alias("source_products"),
    F.max("recommendation_rank").alias("max_rank")
).show(truncate=False)


# COMMAND ----------

# MAGIC %md
# MAGIC ![image_1792474161465.png](./image_1792474161465.png "image_1792474161465.png")

# COMMAND ----------

## 4. build hybrid recommendations

from pyspark.sql import functions as F
from pyspark.sql.window import Window

cooccurrence_train_table = (
    "ecommerce_intelligence.gold."
    "product_cooccurrence_recommendations_train_oct2019"
)

sequential_train_table = (
    "ecommerce_intelligence.gold."
    "sequential_product_recommendations_train_oct2019"
)

cooc = (
    spark.table(cooccurrence_train_table)
    .select(
        "source_product_id",
        "recommended_product_id",
        F.col("recommendation_rank").alias("cooc_rank")
    )
)

seq = (
    spark.table(sequential_train_table)
    .select(
        "source_product_id",
        "recommended_product_id",
        F.col("recommendation_rank").alias("seq_rank")
    )
)

# Full outer join keeps candidates discovered by either model.
hybrid_candidates = (
    cooc.join(
        seq,
        ["source_product_id", "recommended_product_id"],
        "full_outer"
    )
    .withColumn(
        "cooc_rrf",
        F.when(
            F.col("cooc_rank").isNotNull(),
            1.0 / (60.0 + F.col("cooc_rank"))
        ).otherwise(0.0)
    )
    .withColumn(
        "seq_rrf",
        F.when(
            F.col("seq_rank").isNotNull(),
            1.0 / (60.0 + F.col("seq_rank"))
        ).otherwise(0.0)
    )
    .withColumn(
        "hybrid_score",
        F.col("cooc_rrf") + F.col("seq_rrf")
    )
    .withColumn(
        "source_models",
        F.when(
            F.col("cooc_rank").isNotNull()
            & F.col("seq_rank").isNotNull(),
            F.lit("cooccurrence+sequential")
        ).when(
            F.col("cooc_rank").isNotNull(),
            F.lit("cooccurrence")
        ).otherwise(F.lit("sequential"))
    )
)

hybrid_rank_window = (
    Window
    .partitionBy("source_product_id")
    .orderBy(
        F.desc("hybrid_score"),
        F.asc("recommended_product_id")
    )
)

hybrid_recommendations = (
    hybrid_candidates
    .withColumn(
        "recommendation_rank",
        F.row_number().over(hybrid_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "source_product_id",
        "recommended_product_id",
        "hybrid_score",
        "cooc_rank",
        "seq_rank",
        "source_models",
        "recommendation_rank"
    )
)

hybrid_table = (
    "ecommerce_intelligence.gold."
    "hybrid_product_recommendations_train_oct2019"
)

(
    hybrid_recommendations
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(hybrid_table)
)

print("Saved:", hybrid_table)

print("=== HYBRID SUMMARY ===")
spark.table(hybrid_table).agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("source_product_id").alias("source_products"),
    F.max("recommendation_rank").alias("max_rank"),
    F.avg("hybrid_score").alias("avg_hybrid_score")
).show(truncate=False)

print("=== SAMPLE HYBRID RECOMMENDATIONS ===")
display(
    spark.table(hybrid_table)
    .filter(F.col("source_product_id") == 1005115)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

# ## 5. Evaluate hybrid recommender

# from pyspark.sql import functions as F

# hybrid_table = (
#     "ecommerce_intelligence.gold."
#     "hybrid_product_recommendations_train_oct2019"
# )

# # Reuse the context and target DataFrames constructed during M10.
# # eligible_users contains each user's last_viewed_product_id and target_products.
# hybrid_model = spark.table(hybrid_table)

# hybrid_user_recommendations = (
#     eligible_users
#     .join(
#         hybrid_model,
#         eligible_users.last_viewed_product_id
#         == hybrid_model.source_product_id,
#         "left"
#     )
#     .filter(
#         F.col("recommendation_rank").isNull()
#         | (F.col("recommendation_rank") <= 10)
#     )
#     .select(
#         eligible_users.user_id,
#         "target_products",
#         "target_count",
#         "recommended_product_id",
#         "recommendation_rank"
#     )
# )

# # One recommendation set per eligible user.
# hybrid_recommendation_sets = (
#     hybrid_user_recommendations
#     .filter(F.col("recommended_product_id").isNotNull())
#     .groupBy("user_id")
#     .agg(
#         F.collect_set("recommended_product_id").alias(
#             "recommended_products"
#         )
#     )
# )

# hybrid_user_evaluation = (
#     eligible_users
#     .join(hybrid_recommendation_sets, "user_id", "left")
#     .withColumn(
#         "recommended_products",
#         F.coalesce(
#             F.col("recommended_products"),
#             F.expr("cast(array() as array<bigint>)")
#         )
#     )
#     .withColumn(
#         "hits",
#         F.size(
#             F.array_intersect(
#                 F.col("target_products"),
#                 F.col("recommended_products")
#             )
#         )
#     )
#     .withColumn(
#         "recall_at_10",
#         F.col("hits") / F.col("target_count")
#     )
# )

# hybrid_summary = hybrid_user_evaluation.agg(
#     F.count("*").alias("eligible_users"),
#     F.avg("recall_at_10").alias("mean_user_recall_at_10"),
#     F.avg(
#         F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
#     ).alias("hit_rate_at_10"),
#     F.sum("hits").alias("total_hits")
# )

# print("=== HYBRID EVALUATION ===")
# hybrid_summary.show(truncate=False)

# print("=== RECOMMENDATION AVAILABILITY ===")
# print(
#     "Users receiving recommendations:",
#     hybrid_recommendation_sets.select("user_id").distinct().count()
# )
# print(
#     "Eligible users:",
#     eligible_users.select("user_id").distinct().count()
# )

# print("=== CATALOG COVERAGE ===")
# hybrid_catalog_count = (
#     hybrid_user_recommendations
#     .filter(F.col("recommended_product_id").isNotNull())
#     .select("recommended_product_id")
#     .distinct()
#     .count()
# )

# full_catalog_count = (
#     spark.table("ecommerce_intelligence.silver.clickstream_events")
#     .filter(F.col("product_id").isNotNull())
#     .select("product_id")
#     .distinct()
#     .count()
# )

# print("Distinct products recommended:", hybrid_catalog_count)
# print("Full catalog size:", full_catalog_count)
# print(
#     "Catalog coverage (%):",
#     round(100 * hybrid_catalog_count / full_catalog_count, 4)
# )


# COMMAND ----------

## 5A. reconstruct the evaluatio cohort

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

# Context: October 25–28.
context_views = (
    events_df
    .filter(
        (F.col("event_type") == "view")
        & (F.col("event_time") >= F.to_timestamp(F.lit("2019-10-25")))
        & (F.col("event_time") < F.to_timestamp(F.lit("2019-10-29")))
        & F.col("user_id").isNotNull()
        & F.col("product_id").isNotNull()
        & F.col("event_time").isNotNull()
    )
    .select(
        "user_id",
        "product_id",
        "event_time",
        "derived_session_id"
    )
)

last_view_window = (
    Window
    .partitionBy("user_id")
    .orderBy(
        F.desc("event_time"),
        F.desc("derived_session_id"),
        F.desc("product_id")
    )
)

last_viewed_product = (
    context_views
    .withColumn("rn", F.row_number().over(last_view_window))
    .filter(F.col("rn") == 1)
    .select(
        "user_id",
        F.col("product_id").alias("last_viewed_product_id")
    )
)

# Targets: distinct products purchased October 29–31.
purchase_targets = (
    events_df
    .filter(
        (F.col("event_type") == "purchase")
        & (F.col("event_time") >= F.to_timestamp(F.lit("2019-10-29")))
        & (F.col("event_time") < F.to_timestamp(F.lit("2019-11-01")))
        & F.col("user_id").isNotNull()
        & F.col("product_id").isNotNull()
    )
    .select("user_id", "product_id")
    .dropDuplicates(["user_id", "product_id"])
    .groupBy("user_id")
    .agg(F.collect_set("product_id").alias("target_products"))
    .withColumn("target_count", F.size("target_products"))
)

eligible_users = (
    last_viewed_product
    .join(purchase_targets, "user_id", "inner")
)

cohort_count = eligible_users.count()
print("Reconstructed eligible users:", cohort_count)

assert cohort_count == 16828, (
    f"Expected 16828 eligible users, found {cohort_count}"
)

print("Cohort verified: matches M9/M10.")


# COMMAND ----------

## 5B. Evaluate the hhybrid model

from pyspark.sql import functions as F

hybrid_table = (
    "ecommerce_intelligence.gold."
    "hybrid_product_recommendations_train_oct2019"
)

hybrid_model = spark.table(hybrid_table)

hybrid_user_recommendations = (
    eligible_users
    .join(
        hybrid_model,
        eligible_users.last_viewed_product_id
        == hybrid_model.source_product_id,
        "left"
    )
    .filter(
        F.col("recommendation_rank").isNull()
        | (F.col("recommendation_rank") <= 10)
    )
    .select(
        eligible_users.user_id,
        "target_products",
        "target_count",
        "recommended_product_id"
    )
)

hybrid_recommendation_sets = (
    hybrid_user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

hybrid_user_evaluation = (
    eligible_users
    .join(hybrid_recommendation_sets, "user_id", "left")
    .withColumn(
        "recommended_products",
        F.coalesce(
            F.col("recommended_products"),
            F.expr("cast(array() as array<bigint>)")
        )
    )
    .withColumn(
        "hits",
        F.size(
            F.array_intersect(
                F.col("target_products"),
                F.col("recommended_products")
            )
        )
    )
    .withColumn(
        "recall_at_10",
        F.col("hits") / F.col("target_count")
    )
)

print("=== HYBRID EVALUATION ===")
hybrid_user_evaluation.agg(
    F.count("*").alias("eligible_users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)

print("=== RECOMMENDATION AVAILABILITY ===")
print(
    "Users receiving recommendations:",
    hybrid_recommendation_sets.select("user_id").distinct().count()
)

print("=== CATALOG COVERAGE ===")
hybrid_catalog_count = (
    hybrid_user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .select("recommended_product_id")
    .distinct()
    .count()
)

full_catalog_count = (
    spark.table("ecommerce_intelligence.silver.clickstream_events")
    .filter(F.col("product_id").isNotNull())
    .select("product_id")
    .distinct()
    .count()
)

print("Distinct products recommended:", hybrid_catalog_count)
print("Full catalog size:", full_catalog_count)
print(
    "Catalog coverage (%):",
    round(100 * hybrid_catalog_count / full_catalog_count, 4)
)


# COMMAND ----------

# MAGIC %md
# MAGIC ![image_1792480696141.png](./image_1792480696141.png "image_1792480696141.png")

# COMMAND ----------

## 6. Compare all 3 models

from pyspark.sql import functions as F

# Add the same evaluation metadata used by M9 and M10.
hybrid_user_evaluation_final = (
    hybrid_user_evaluation
    .withColumn("model_name", F.lit("hybrid_rrf"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .select(
        "user_id",
        "target_count",
        "hits",
        "recall_at_10",
        "model_name",
        "k",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive"
    )
)

hybrid_summary_final = (
    hybrid_user_evaluation_final
    .agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("hit_rate_at_10"),
        F.sum("hits").alias("total_hits")
    )
    .withColumn("model_name", F.lit("hybrid_rrf"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .select(
        "eligible_users",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "total_hits",
        "model_name",
        "k",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive"
    )
)

user_eval_table = (
    "ecommerce_intelligence.gold."
    "hybrid_recommendation_user_evaluation"
)
summary_table = (
    "ecommerce_intelligence.gold."
    "hybrid_recommendation_evaluation"
)

(
    hybrid_user_evaluation_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(user_eval_table)
)

(
    hybrid_summary_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(summary_table)
)

print("Saved user evaluation:", user_eval_table)
print("Saved aggregate evaluation:", summary_table)

print("=== COMPARISON: M9 + M10 + M11 ===")

comparison = (
    spark.table(
        "ecommerce_intelligence.gold.recommendation_baseline_evaluation"
    )
    .select(
        "model_name",
        "eligible_users",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "total_hits"
    )
    .unionByName(
        spark.table(
            "ecommerce_intelligence.gold.sequential_recommendation_evaluation"
        ).select(
            "model_name",
            "eligible_users",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits"
        )
    )
    .unionByName(
        spark.table(summary_table).select(
            "model_name",
            "eligible_users",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits"
        )
    )
)

comparison.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)

print("=== PERSISTENCE VERIFICATION ===")
print("Hybrid user rows:", spark.table(user_eval_table).count())
print("Hybrid summary rows:", spark.table(summary_table).count())


# COMMAND ----------

## 7. Build a co-occurence-fist hybrid with sequential fallback

from pyspark.sql import functions as F
from pyspark.sql.window import Window

cooc = (
    spark.table(
        "ecommerce_intelligence.gold."
        "product_cooccurrence_recommendations_train_oct2019"
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        F.col("recommendation_rank").alias("source_rank")
    )
    .withColumn("source_model", F.lit("cooccurrence"))
    .withColumn("source_priority", F.lit(1))
)

seq = (
    spark.table(
        "ecommerce_intelligence.gold."
        "sequential_product_recommendations_train_oct2019"
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        F.col("recommendation_rank").alias("source_rank")
    )
    .withColumn("source_model", F.lit("sequential"))
    .withColumn("source_priority", F.lit(2))
)

# For each source product, keep co-occurrence candidates first.
# Sequential candidates fill slots left by co-occurrence.
personalized_candidates = cooc.unionByName(seq)

candidate_dedup_window = (
    Window
    .partitionBy("source_product_id", "recommended_product_id")
    .orderBy("source_priority", "source_rank")
)

personalized_deduplicated = (
    personalized_candidates
    .withColumn("candidate_rn", F.row_number().over(candidate_dedup_window))
    .filter(F.col("candidate_rn") == 1)
    .drop("candidate_rn")
)

personalized_rank_window = (
    Window
    .partitionBy("source_product_id")
    .orderBy(
        "source_priority",
        "source_rank",
        "recommended_product_id"
    )
)

personalized_top10 = (
    personalized_deduplicated
    .withColumn(
        "recommendation_rank",
        F.row_number().over(personalized_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "source_product_id",
        "recommended_product_id",
        "recommendation_rank",
        "source_model"
    )
)

print("=== CO-OCCURRENCE-FIRST PERSONALIZED SUMMARY ===")
personalized_top10.agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("source_product_id").alias("source_products"),
    F.max("recommendation_rank").alias("max_rank")
).show(truncate=False)

print("=== SOURCE MODEL DISTRIBUTION ===")
personalized_top10.groupBy("source_model").agg(
    F.count("*").alias("candidate_rows")
).show(truncate=False)

print("=== SAMPLE ===")
display(
    personalized_top10
    .filter(F.col("source_product_id") == 1005115)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

## 8. Evaluate co-occurence-first recommendation

from pyspark.sql import functions as F

# Join each user's last viewed product to the personalized top-10 list.
personalized_user_recs = (
    eligible_users
    .join(
        personalized_top10,
        eligible_users.last_viewed_product_id
        == personalized_top10.source_product_id,
        "left"
    )
    .select(
        eligible_users.user_id,
        "target_products",
        "target_count",
        "recommended_product_id"
    )
)

personalized_rec_sets = (
    personalized_user_recs
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

personalized_user_eval = (
    eligible_users
    .join(personalized_rec_sets, "user_id", "left")
    .withColumn(
        "recommended_products",
        F.coalesce(
            F.col("recommended_products"),
            F.expr("cast(array() as array<bigint>)")
        )
    )
    .withColumn(
        "hits",
        F.size(
            F.array_intersect(
                F.col("target_products"),
                F.col("recommended_products")
            )
        )
    )
    .withColumn(
        "recall_at_10",
        F.col("hits") / F.col("target_count")
    )
)

print("=== CO-OCCURRENCE-FIRST EVALUATION ===")
personalized_user_eval.agg(
    F.count("*").alias("eligible_users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)

print("Users receiving recommendations:",
      personalized_rec_sets.select("user_id").distinct().count())

print("=== RECOMMENDATION COVERAGE ===")
personalized_top10.select(
    F.countDistinct("recommended_product_id").alias(
        "distinct_recommended_products"
    ),
    F.countDistinct("source_product_id").alias(
        "source_products"
    )
).show(truncate=False)


# COMMAND ----------

## 9. Add popularity fallback

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Personalized recommendations: co-occurrence first, sequential fallback.
personalized = personalized_top10.select(
    "source_product_id",
    "recommended_product_id",
    "recommendation_rank"
)

user_context = eligible_users.select(
    "user_id",
    "last_viewed_product_id"
)

user_personalized = (
    user_context
    .join(
        personalized,
        user_context.last_viewed_product_id
        == personalized.source_product_id,
        "left"
    )
    .filter(F.col("recommended_product_id").isNotNull())
    .select(
        "user_id",
        "recommended_product_id",
        F.col("recommendation_rank").alias("source_rank"),
        F.lit(1).alias("source_priority")
    )
    .dropDuplicates(["user_id", "recommended_product_id"])
)

# Find users with fewer than 10 personalized recommendations.
personalized_counts = (
    user_personalized
    .groupBy("user_id")
    .agg(F.count("*").alias("personalized_count"))
)

users_needing_fallback = (
    user_context
    .join(personalized_counts, "user_id", "left")
    .withColumn(
        "personalized_count",
        F.coalesce(F.col("personalized_count"), F.lit(0))
    )
    .filter(F.col("personalized_count") < 10)
    .select("user_id")
)

# Training-only top-100 popularity candidates.
popularity = (
    spark.table(
        "ecommerce_intelligence.gold.product_popularity_train_oct2019"
    )
    .select(
        F.col("product_id").alias("recommended_product_id"),
        F.col("popularity_rank").alias("source_rank")
    )
)

user_popularity = (
    users_needing_fallback
    .crossJoin(popularity)
    .join(
        user_personalized.select(
            "user_id", "recommended_product_id"
        ),
        ["user_id", "recommended_product_id"],
        "left_anti"
    )
    .select(
        "user_id",
        "recommended_product_id",
        "source_rank",
        F.lit(2).alias("source_priority")
    )
)

# Both branches now have exactly the same columns and types.
combined_candidates = (
    user_personalized
    .unionByName(user_popularity)
)

user_rank_window = (
    Window
    .partitionBy("user_id")
    .orderBy(
        "source_priority",
        "source_rank",
        "recommended_product_id"
    )
)

hybrid_fallback_user_recs = (
    combined_candidates
    .withColumn(
        "final_rank",
        F.row_number().over(user_rank_window)
    )
    .filter(F.col("final_rank") <= 10)
    .select("user_id", "recommended_product_id", "final_rank")
)

print("=== HYBRID WITH POPULARITY FALLBACK ===")
hybrid_fallback_user_recs.agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("user_id").alias("users_with_recommendations"),
    F.countDistinct("recommended_product_id").alias(
        "distinct_recommended_products"
    )
).show(truncate=False)

print("=== SAMPLE RECOMMENDATIONS ===")
display(
    hybrid_fallback_user_recs
    .filter(F.col("user_id") == 434715713)
    .orderBy("final_rank")
)


# COMMAND ----------

## 10. Evaluate hybrid with popularity fallback

from pyspark.sql import functions as F

# Build the recommendation set for each user.
fallback_rec_sets = (
    hybrid_fallback_user_recs
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

fallback_user_evaluation = (
    eligible_users
    .join(fallback_rec_sets, "user_id", "left")
    .withColumn(
        "hits",
        F.size(
            F.array_intersect(
                F.col("target_products"),
                F.col("recommended_products")
            )
        )
    )
    .withColumn(
        "recall_at_10",
        F.col("hits") / F.col("target_count")
    )
)

fallback_summary = fallback_user_evaluation.agg(
    F.count("*").alias("eligible_users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
)

print("=== HYBRID + POPULARITY FALLBACK EVALUATION ===")
fallback_summary.show(truncate=False)

fallback_catalog_count = (
    hybrid_fallback_user_recs
    .select("recommended_product_id")
    .distinct()
    .count()
)

full_catalog_count = (
    spark.table("ecommerce_intelligence.silver.clickstream_events")
    .filter(F.col("product_id").isNotNull())
    .select("product_id")
    .distinct()
    .count()
)

print("Distinct recommended products:", fallback_catalog_count)
print("Full catalog size:", full_catalog_count)
print(
    "Catalog coverage (%):",
    round(100 * fallback_catalog_count / full_catalog_count, 4)
)

# Compare against the existing model summaries.
comparison = (
    spark.table(
        "ecommerce_intelligence.gold.recommendation_baseline_evaluation"
    )
    .select(
        "model_name",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "total_hits"
    )
    .unionByName(
        spark.table(
            "ecommerce_intelligence.gold.sequential_recommendation_evaluation"
        ).select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits"
        )
    )
    .unionByName(
        spark.table(
            "ecommerce_intelligence.gold.hybrid_recommendation_evaluation"
        ).select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits"
        )
    )
    .unionByName(
        fallback_summary
        .withColumn("model_name", F.lit("hybrid_popularity_fallback"))
        .select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits"
        )
    )
)

print("=== ALL MODEL COMPARISON ===")
comparison.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)


# COMMAND ----------

## 11. Persist the final M11 experiment

from pyspark.sql import functions as F

# Final user-level evaluation with metadata.
fallback_user_evaluation_final = (
    fallback_user_evaluation
    .withColumn("model_name", F.lit("hybrid_popularity_fallback"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .select(
        "user_id",
        "target_count",
        "hits",
        "recall_at_10",
        "model_name",
        "k",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive"
    )
)

fallback_summary_final = (
    fallback_user_evaluation_final
    .agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("hit_rate_at_10"),
        F.sum("hits").alias("total_hits")
    )
    .withColumn("model_name", F.lit("hybrid_popularity_fallback"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .select(
        "eligible_users",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "total_hits",
        "model_name",
        "k",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive"
    )
)

user_table = (
    "ecommerce_intelligence.gold."
    "hybrid_popularity_fallback_user_evaluation"
)
summary_table = (
    "ecommerce_intelligence.gold."
    "hybrid_popularity_fallback_evaluation"
)

(
    fallback_user_evaluation_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(user_table)
)

(
    fallback_summary_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(summary_table)
)

print("Saved user-level table:", user_table)
print("Saved summary table:", summary_table)

print("=== VERIFICATION ===")
print("User rows:", spark.table(user_table).count())
print("Summary rows:", spark.table(summary_table).count())
spark.table(summary_table).show(truncate=False)


# COMMAND ----------

## Verify persisted tables
from pyspark.sql import functions as F

SUMMARY_TABLE = (
    "ecommerce_intelligence.gold."
    "hybrid_popularity_fallback_evaluation"
)

USER_TABLE = (
    "ecommerce_intelligence.gold."
    "hybrid_popularity_fallback_user_evaluation"
)

summary_df = spark.table(SUMMARY_TABLE)
user_df = spark.table(USER_TABLE)

print("=== PERSISTED SUMMARY ===")
summary_df.show(truncate=False)

print("=== USER-LEVEL ROW COUNT ===")
print("Rows:", user_df.count())
print("Distinct users:", user_df.select("user_id").distinct().count())

print("=== EVALUATION METADATA ===")
user_df.select(
    "model_name",
    "k",
    "context_start",
    "context_end_exclusive",
    "target_start",
    "target_end_exclusive"
).distinct().show(truncate=False)

print("=== RECALL DISTRIBUTION ===")
user_df.agg(
    F.min("recall_at_10").alias("min_recall"),
    F.avg("recall_at_10").alias("mean_recall"),
    F.max("recall_at_10").alias("max_recall"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

