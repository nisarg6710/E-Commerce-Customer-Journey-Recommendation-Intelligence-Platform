# Databricks notebook source
## reconstruct and verufy the evaluation cohort

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

# Context views: October 25–28, inclusive.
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

# Select each user's most recently viewed product.
# Tie-breakers make the selection deterministic.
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

# Distinct products purchased October 29–31, inclusive.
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
    .agg(
        F.collect_set("product_id").alias("target_products")
    )
    .withColumn("target_count", F.size("target_products"))
)

# Eligible users have context views and at least one target purchase.
eligible_users = (
    last_viewed_product
    .join(purchase_targets, "user_id", "inner")
)

print("=== M12 COHORT VERIFICATION ===")
eligible_users.agg(
    F.count("*").alias("eligible_users"),
    F.avg("target_count").alias("avg_distinct_target_products")
).show(truncate=False)

print("=== CONTEXT AND TARGET COUNTS ===")
print("Users with context views:", last_viewed_product.count())
print("Users with target purchases:", purchase_targets.count())

assert eligible_users.count() == 16828, (
    "The eligible cohort differs from the M9/M10/M11 evaluation cohort."
)

print("PASS: Eligible cohort matches the previous evaluation protocol.")


# COMMAND ----------

## generate comparable recommendation

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Source 1: training-only co-occurrence.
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
)

# Source 2: training-only sequential transitions.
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
)

# Source 3: training-only popularity, same top-100 list for all users.
popularity = (
    spark.table(
        "ecommerce_intelligence.gold.product_popularity_train_oct2019"
    )
    .select(
        F.col("product_id").alias("recommended_product_id"),
        F.col("popularity_rank").alias("source_rank")
    )
    .withColumn("model_name", F.lit("purchase_popularity"))
)

# Co-occurrence recommendations per eligible user.
user_context = eligible_users.select(
    "user_id", "last_viewed_product_id"
)

cooc_user = (
    user_context
    .join(
        cooc,
        user_context.last_viewed_product_id == cooc.source_product_id,
        "left"
    )
    .filter(F.col("source_rank").isNull() | (F.col("source_rank") <= 10))
    .select(
        "user_id",
        "recommended_product_id",
        F.col("source_rank").alias("recommendation_rank")
    )
)

# Sequential recommendations per eligible user.
seq_user = (
    user_context
    .join(
        seq,
        user_context.last_viewed_product_id == seq.source_product_id,
        "left"
    )
    .filter(F.col("source_rank").isNull() | (F.col("source_rank") <= 10))
    .select(
        "user_id",
        "recommended_product_id",
        F.col("source_rank").alias("recommendation_rank")
    )
)

# Popularity recommendations for every eligible user.
pop_user = (
    user_context
    .crossJoin(popularity)
    .select(
        "user_id",
        "recommended_product_id",
        F.col("source_rank").alias("recommendation_rank")
    )
)

# RRF candidates: merge both ranking sources for each last-viewed product.
rrf_candidates = (
    cooc.alias("c")
    .join(
        seq.alias("s"),
        ["source_product_id", "recommended_product_id"],
        "full_outer"
    )
    .withColumn(
        "cooc_score",
        F.when(
            F.col("c.source_rank").isNotNull(),
            1.0 / (60.0 + F.col("c.source_rank"))
        ).otherwise(0.0)
    )
    .withColumn(
        "seq_score",
        F.when(
            F.col("s.source_rank").isNotNull(),
            1.0 / (60.0 + F.col("s.source_rank"))
        ).otherwise(0.0)
    )
    .withColumn(
        "rrf_score",
        F.col("cooc_score") + F.col("seq_score")
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        "rrf_score"
    )
)

rrf_rank_window = (
    Window
    .partitionBy("source_product_id")
    .orderBy(
        F.desc("rrf_score"),
        F.asc("recommended_product_id")
    )
)

rrf_top10 = (
    rrf_candidates
    .withColumn(
        "recommendation_rank",
        F.row_number().over(rrf_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "source_product_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

rrf_user = (
    user_context
    .join(
        rrf_top10,
        user_context.last_viewed_product_id == rrf_top10.source_product_id,
        "left"
    )
    .select(
        "user_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

# Attach the same future target set to each model's recommendations.
model_recommendations = (
    cooc_user.withColumn("model_name", F.lit("session_cooccurrence"))
    .unionByName(
        seq_user.withColumn("model_name", F.lit("sequential_transition"))
    )
    .unionByName(
        pop_user.withColumn("model_name", F.lit("purchase_popularity"))
    )
    .unionByName(
        rrf_user.withColumn("model_name", F.lit("hybrid_rrf"))
    )
)

print("=== RECOMMENDATION ROWS BY MODEL ===")
model_recommendations.groupBy("model_name").agg(
    F.count("*").alias("rows"),
    F.countDistinct("user_id").alias("users"),
    F.countDistinct("recommended_product_id").alias("distinct_products")
).show(truncate=False)


# COMMAND ----------

## 3. calculate comparable evaluation metric
## Now we'll calculate Recall@10 and hit rate@10 consistently across all four models. We'll also calculate recommendation availability and catalog coverage.


from pyspark.sql import functions as F

# Attach future purchase targets to recommendation rows.
evaluation_rows = (
    model_recommendations
    .join(
        eligible_users.select(
            "user_id",
            "target_products",
            "target_count"
        ),
        "user_id",
        "inner"
    )
)

recommendation_sets = (
    evaluation_rows
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("user_id", "model_name")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

model_names = [
    "session_cooccurrence",
    "sequential_transition",
    "purchase_popularity",
    "hybrid_rrf"
]

model_name_df = spark.createDataFrame(
    [(name,) for name in model_names],
    ["model_name"]
)

evaluation_cohort = (
    eligible_users
    .select("user_id", "target_products", "target_count")
    .crossJoin(model_name_df)
)

user_model_evaluation = (
    evaluation_cohort
    .join(recommendation_sets, ["user_id", "model_name"], "left")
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
    .withColumn(
        "has_recommendations",
        F.size("recommended_products") > 0
    )
)

# Metrics per model, excluding catalog coverage for now.
evaluation_summary = (
    user_model_evaluation
    .groupBy("model_name")
    .agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("hit_rate_at_10"),
        F.sum("hits").alias("total_hits"),
        F.avg(
            F.col("has_recommendations").cast("double")
        ).alias("recommendation_availability")
    )
)

# Calculate distinct recommended products independently per model.
catalog_coverage = (
    model_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("model_name")
    .agg(
        F.countDistinct("recommended_product_id").alias(
            "distinct_products"
        )
    )
)

full_catalog_count = (
    spark.table("ecommerce_intelligence.silver.clickstream_events")
    .filter(F.col("product_id").isNotNull())
    .select("product_id")
    .distinct()
    .count()
)

evaluation_summary = (
    evaluation_summary
    .join(catalog_coverage, "model_name", "left")
    .withColumn(
        "catalog_coverage_pct",
        F.lit(100.0) * F.col("distinct_products") / F.lit(full_catalog_count)
    )
)

print("Full catalog products:", full_catalog_count)
print("=== STANDARDIZED MODEL EVALUATION ===")
evaluation_summary.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)

print("=== USER-LEVEL ROW COUNTS ===")
user_model_evaluation.groupBy("model_name").count().show(truncate=False)


# COMMAND ----------

### 3B. orrect popularity for top-10

# Limit the popularity baseline to top 10, matching the other models.
popularity_top10 = (
    spark.table(
        "ecommerce_intelligence.gold.product_popularity_train_oct2019"
    )
    .filter(F.col("popularity_rank") <= 10)
    .select(
        F.col("product_id").alias("recommended_product_id"),
        F.col("popularity_rank").alias("recommendation_rank")
    )
)

pop_user = (
    user_context
    .crossJoin(popularity_top10)
    .select(
        "user_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

# Rebuild the four-model recommendation DataFrame.
model_recommendations = (
    cooc_user.withColumn("model_name", F.lit("session_cooccurrence"))
    .unionByName(
        seq_user.withColumn("model_name", F.lit("sequential_transition"))
    )
    .unionByName(
        pop_user.withColumn("model_name", F.lit("purchase_popularity"))
    )
    .unionByName(
        rrf_user.withColumn("model_name", F.lit("hybrid_rrf"))
    )
)

print("=== RECOMMENDATION COUNTS AFTER CORRECTION ===")
model_recommendations.groupBy("model_name").agg(
    F.count("*").alias("rows"),
    F.countDistinct("user_id").alias("users"),
    F.countDistinct("recommended_product_id").alias("distinct_products")
).show(truncate=False)

print("Popularity recommendations per user (expected 10):")
pop_user.groupBy("user_id").count().agg(
    F.min("count").alias("min_recommendations"),
    F.max("count").alias("max_recommendations"),
    F.avg("count").alias("avg_recommendations")
).show(truncate=False)


# COMMAND ----------

## re-run step-3:-

from pyspark.sql import functions as F

# Attach future purchase targets to recommendation rows.
evaluation_rows = (
    model_recommendations
    .join(
        eligible_users.select(
            "user_id",
            "target_products",
            "target_count"
        ),
        "user_id",
        "inner"
    )
)

recommendation_sets = (
    evaluation_rows
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("user_id", "model_name")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

model_names = [
    "session_cooccurrence",
    "sequential_transition",
    "purchase_popularity",
    "hybrid_rrf"
]

model_name_df = spark.createDataFrame(
    [(name,) for name in model_names],
    ["model_name"]
)

evaluation_cohort = (
    eligible_users
    .select("user_id", "target_products", "target_count")
    .crossJoin(model_name_df)
)

user_model_evaluation = (
    evaluation_cohort
    .join(recommendation_sets, ["user_id", "model_name"], "left")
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
    .withColumn(
        "has_recommendations",
        F.size("recommended_products") > 0
    )
)

# Metrics per model, excluding catalog coverage for now.
evaluation_summary = (
    user_model_evaluation
    .groupBy("model_name")
    .agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("hit_rate_at_10"),
        F.sum("hits").alias("total_hits"),
        F.avg(
            F.col("has_recommendations").cast("double")
        ).alias("recommendation_availability")
    )
)

# Calculate distinct recommended products independently per model.
catalog_coverage = (
    model_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("model_name")
    .agg(
        F.countDistinct("recommended_product_id").alias(
            "distinct_products"
        )
    )
)

full_catalog_count = (
    spark.table("ecommerce_intelligence.silver.clickstream_events")
    .filter(F.col("product_id").isNotNull())
    .select("product_id")
    .distinct()
    .count()
)

evaluation_summary = (
    evaluation_summary
    .join(catalog_coverage, "model_name", "left")
    .withColumn(
        "catalog_coverage_pct",
        F.lit(100.0) * F.col("distinct_products") / F.lit(full_catalog_count)
    )
)

print("Full catalog products:", full_catalog_count)
print("=== STANDARDIZED MODEL EVALUATION ===")
evaluation_summary.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)

print("=== USER-LEVEL ROW COUNTS ===")
user_model_evaluation.groupBy("model_name").count().show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ![image_1792510830838.png](./image_1792510830838.png "image_1792510830838.png")

# COMMAND ----------

## 6. Persist the standardized evaluation

from pyspark.sql import functions as F

# Add evaluation protocol metadata.
evaluation_summary_final = (
    evaluation_summary
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .withColumn("evaluation_protocol", F.lit("last_viewed_product"))
)

user_model_evaluation_final = (
    user_model_evaluation
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    .withColumn("evaluation_protocol", F.lit("last_viewed_product"))
)

summary_table = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_evaluation"
)
user_table = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_user_evaluation"
)

(
    evaluation_summary_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(summary_table)
)

(
    user_model_evaluation_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(user_table)
)

print("Saved aggregate evaluation:", summary_table)
print("Saved user-level evaluation:", user_table)

print("=== VERIFICATION ===")
print("Aggregate rows:", spark.table(summary_table).count())
print("User-level rows:", spark.table(user_table).count())

spark.table(summary_table).select(
    "model_name",
    "eligible_users",
    "mean_user_recall_at_10",
    "hit_rate_at_10",
    "total_hits",
    "recommendation_availability",
    "distinct_products",
    "catalog_coverage_pct"
).orderBy(F.desc("mean_user_recall_at_10")).show(truncate=False)



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

