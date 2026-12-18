# Databricks notebook source
## 1. Profile multi-product context

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

# Context window: October 25–28, 2019.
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
    .select("user_id", "product_id", "event_time")
)

# One row per distinct user-product pair.
# Keep the latest view time for deterministic ordering.
user_product_context = (
    context_views
    .groupBy("user_id", "product_id")
    .agg(F.max("event_time").alias("last_view_time"))
)

# Reconstruct future purchase targets.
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

# Match the M12 eligible cohort.
eligible_users = (
    user_product_context
    .select("user_id")
    .distinct()
    .join(purchase_targets, "user_id", "inner")
    .select("user_id", "target_products", "target_count")
    .distinct()
)

assert eligible_users.count() == 16828, (
    "Eligible cohort does not match M12."
)

eligible_context = user_product_context.join(
    eligible_users.select("user_id"),
    "user_id",
    "inner"
)

# Measure distinct viewed products per eligible user.
context_counts = (
    eligible_context
    .groupBy("user_id")
    .agg(F.count("*").alias("distinct_context_products"))
)

print("=== COHORT CHECK ===")
print("Eligible users:", eligible_users.count())

print("=== DISTINCT CONTEXT PRODUCT DISTRIBUTION ===")
context_counts.agg(
    F.count("*").alias("users_with_context"),
    F.avg("distinct_context_products").alias("mean_products"),
    F.expr(
        "percentile_approx(distinct_context_products, 0.50)"
    ).alias("median_products"),
    F.expr(
        "percentile_approx(distinct_context_products, 0.90)"
    ).alias("p90_products"),
    F.max("distinct_context_products").alias("max_products"),
    F.sum(
        F.when(F.col("distinct_context_products") >= 5, 1).otherwise(0)
    ).alias("users_with_at_least_5_products"),
    F.sum(
        F.when(F.col("distinct_context_products") >= 10, 1).otherwise(0)
    ).alias("users_with_at_least_10_products")
).show(truncate=False)

print("=== CONTEXT SIZE DISTRIBUTION ===")
(
    context_counts
    .withColumn(
        "context_bucket",
        F.when(F.col("distinct_context_products") == 1, "1")
        .when(F.col("distinct_context_products") <= 3, "2-3")
        .when(F.col("distinct_context_products") <= 5, "4-5")
        .when(F.col("distinct_context_products") <= 10, "6-10")
        .otherwise("11+")
    )
    .groupBy("context_bucket")
    .agg(F.count("*").alias("users"))
    .orderBy(
        F.when(F.col("context_bucket") == "1", 1)
        .when(F.col("context_bucket") == "2-3", 2)
        .when(F.col("context_bucket") == "4-5", 3)
        .when(F.col("context_bucket") == "6-10", 4)
        .otherwise(5)
    )
    .show(truncate=False)
)


# COMMAND ----------

## 2. Build the bounded multi-product context

from pyspark.sql import functions as F
from pyspark.sql.window import Window

CONTEXT_LIMIT = 10

# Rank each user's distinct viewed products by recency.
context_window = Window.partitionBy("user_id").orderBy(
    F.col("last_view_time").desc(),
    F.col("product_id").desc()
)

multi_product_context = (
    eligible_context
    .withColumn(
        "context_rank",
        F.row_number().over(context_window)
    )
    .filter(F.col("context_rank") <= CONTEXT_LIMIT)
    .select(
        "user_id",
        "product_id",
        "last_view_time",
        "context_rank"
    )
)

print("=== MULTI-PRODUCT CONTEXT SUMMARY ===")

multi_product_context.groupBy("user_id").agg(
    F.count("*").alias("context_products")
).agg(
    F.count("*").alias("users"),
    F.avg("context_products").alias("avg_context_products"),
    F.expr(
        "percentile_approx(context_products, 0.50)"
    ).alias("median_context_products"),
    F.min("context_products").alias("min_context_products"),
    F.max("context_products").alias("max_context_products")
).show(truncate=False)

print("=== CONTEXT ROWS ===")
print("Selected user-product rows:", multi_product_context.count())

print("=== SAMPLE RECENT CONTEXT ===")
display(
    multi_product_context
    .filter(F.col("user_id") == 434715713)
    .orderBy("context_rank")
)


# COMMAND ----------

## 3. generate multi-product co-occurence recommendation

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Load the training-only co-occurrence recommendations.
cooc = (
    spark.table(
        "ecommerce_intelligence.gold."
        "product_cooccurrence_recommendations_train_oct2019"
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

# Join each viewed context product to its candidate recommendations.
context_candidates = (
    multi_product_context.alias("ctx")
    .join(
        cooc.alias("rec"),
        F.col("ctx.product_id") == F.col("rec.source_product_id"),
        "inner"
    )
    .select(
        F.col("ctx.user_id").alias("user_id"),
        F.col("ctx.product_id").alias("context_product_id"),
        F.col("ctx.context_rank").alias("context_rank"),
        F.col("rec.recommended_product_id").alias(
            "recommended_product_id"
        ),
        F.col("rec.recommendation_rank").alias("source_rank")
    )
    # Do not recommend products already viewed in the context.
    .join(
        multi_product_context.select(
            "user_id",
            F.col("product_id").alias("viewed_product_id")
        ),
        ["user_id"],
        "left"
    )
    .filter(
        F.col("recommended_product_id") != F.col("viewed_product_id")
    )
    .drop("viewed_product_id")
)

# Weighted reciprocal-rank score:
# recent context products contribute more; stronger source ranks score higher.
context_candidates = context_candidates.withColumn(
    "candidate_score",
    (
        F.lit(1.0) / (F.col("context_rank") + F.lit(1.0))
    ) * (
        F.lit(1.0) / (F.lit(60.0) + F.col("source_rank"))
    )
)

# Aggregate evidence across the user's context products.
personalized_candidates = (
    context_candidates
    .groupBy("user_id", "recommended_product_id")
    .agg(
        F.sum("candidate_score").alias("personalized_score"),
        F.countDistinct("context_product_id").alias(
            "supporting_context_products"
        )
    )
)

user_rank_window = Window.partitionBy("user_id").orderBy(
    F.col("personalized_score").desc(),
    F.col("supporting_context_products").desc(),
    F.col("recommended_product_id").asc()
)

multi_product_cooc_user_recs = (
    personalized_candidates
    .withColumn(
        "recommendation_rank",
        F.row_number().over(user_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "user_id",
        "recommended_product_id",
        "personalized_score",
        "supporting_context_products",
        "recommendation_rank"
    )
)

print("=== MULTI-PRODUCT CO-OCCURRENCE SUMMARY ===")
multi_product_cooc_user_recs.agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("user_id").alias("users_with_recommendations"),
    F.countDistinct("recommended_product_id").alias(
        "distinct_recommended_products"
    ),
    F.avg("recommendation_rank").alias("avg_recommendation_rank")
).show(truncate=False)

print("=== RECOMMENDATION COUNTS PER USER ===")
multi_product_cooc_user_recs.groupBy("user_id").count().agg(
    F.min("count").alias("min_recommendations"),
    F.max("count").alias("max_recommendations"),
    F.avg("count").alias("avg_recommendations")
).show(truncate=False)

print("=== SAMPLE RECOMMENDATIONS ===")
display(
    multi_product_cooc_user_recs
    .filter(F.col("user_id") == 434715713)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

# 4: Evaluate multi-product co-occurrence

from pyspark.sql import functions as F

# Build a recommendation set for each user.
multi_product_rec_sets = (
    multi_product_cooc_user_recs
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

# Preserve every eligible user, including users with no recommendations.
multi_product_user_evaluation = (
    eligible_users
    .select("user_id", "target_products", "target_count")
    .join(multi_product_rec_sets, "user_id", "left")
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

multi_product_cooc_summary = (
    multi_product_user_evaluation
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
    .withColumn("model_name", F.lit("multi_product_cooccurrence"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
)

print("=== M13 MULTI-PRODUCT CO-OCCURRENCE EVALUATION ===")
multi_product_cooc_summary.select(
    "model_name",
    "eligible_users",
    "mean_user_recall_at_10",
    "hit_rate_at_10",
    "total_hits",
    "recommendation_availability"
).show(truncate=False)

# Compare against the persisted standardized M12 baseline.
m12_baseline = spark.table(
    "ecommerce_intelligence.gold.standardized_recommendation_evaluation"
)

print("=== M12 BASELINE COMPARISON ===")
comparison = (
    m12_baseline
    .select(
        "model_name",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "recommendation_availability"
    )
    .unionByName(
        multi_product_cooc_summary.select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "recommendation_availability"
        )
    )
)

comparison.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)


# COMMAND ----------

## 5. Build multi product sequential recommendation


from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Load the training-only sequential transition recommendations.
seq = (
    spark.table(
        "ecommerce_intelligence.gold."
        "sequential_product_recommendations_train_oct2019"
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

# Generate candidates from every product in each user's bounded context.
seq_context_candidates = (
    multi_product_context.alias("ctx")
    .join(
        seq.alias("rec"),
        F.col("ctx.product_id") == F.col("rec.source_product_id"),
        "inner"
    )
    .select(
        F.col("ctx.user_id").alias("user_id"),
        F.col("ctx.product_id").alias("context_product_id"),
        F.col("ctx.context_rank").alias("context_rank"),
        F.col("rec.recommended_product_id").alias(
            "recommended_product_id"
        ),
        F.col("rec.recommendation_rank").alias("source_rank")
    )
)

# Exclude products already present in the user's context.
viewed_products = multi_product_context.select(
    "user_id",
    F.col("product_id").alias("viewed_product_id")
)

seq_context_candidates = (
    seq_context_candidates
    .join(viewed_products, "user_id", "left")
    .filter(
        F.col("recommended_product_id") != F.col("viewed_product_id")
    )
    .drop("viewed_product_id")
)

# Weight more recent context products and higher-ranked transitions more.
seq_context_candidates = seq_context_candidates.withColumn(
    "candidate_score",
    (
        F.lit(1.0) / (F.col("context_rank") + F.lit(1.0))
    ) * (
        F.lit(1.0) / (F.lit(60.0) + F.col("source_rank"))
    )
)

# Aggregate scores across all context products.
multi_product_seq_candidates = (
    seq_context_candidates
    .groupBy("user_id", "recommended_product_id")
    .agg(
        F.sum("candidate_score").alias("personalized_score"),
        F.countDistinct("context_product_id").alias(
            "supporting_context_products"
        )
    )
)

seq_user_rank_window = Window.partitionBy("user_id").orderBy(
    F.col("personalized_score").desc(),
    F.col("supporting_context_products").desc(),
    F.col("recommended_product_id").asc()
)

multi_product_seq_user_recs = (
    multi_product_seq_candidates
    .withColumn(
        "recommendation_rank",
        F.row_number().over(seq_user_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "user_id",
        "recommended_product_id",
        "personalized_score",
        "supporting_context_products",
        "recommendation_rank"
    )
)

print("=== MULTI-PRODUCT SEQUENTIAL SUMMARY ===")
multi_product_seq_user_recs.agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("user_id").alias("users_with_recommendations"),
    F.countDistinct("recommended_product_id").alias(
        "distinct_recommended_products"
    )
).show(truncate=False)

print("=== RECOMMENDATION COUNTS PER USER ===")
multi_product_seq_user_recs.groupBy("user_id").count().agg(
    F.min("count").alias("min_recommendations"),
    F.max("count").alias("max_recommendations"),
    F.avg("count").alias("avg_recommendations")
).show(truncate=False)

print("=== SAMPLE RECOMMENDATIONS ===")
display(
    multi_product_seq_user_recs
    .filter(F.col("user_id") == 434715713)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

## evaluate multi-product sequential recommendations

from pyspark.sql import functions as F

# Build one recommendation set per user.
multi_product_seq_rec_sets = (
    multi_product_seq_user_recs
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

# Preserve all eligible users, including users without recommendations.
multi_product_seq_user_evaluation = (
    eligible_users
    .select("user_id", "target_products", "target_count")
    .join(multi_product_seq_rec_sets, "user_id", "left")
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

multi_product_seq_summary = (
    multi_product_seq_user_evaluation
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
    .withColumn("model_name", F.lit("multi_product_sequential"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
)

print("=== M13 MULTI-PRODUCT SEQUENTIAL EVALUATION ===")
multi_product_seq_summary.select(
    "model_name",
    "eligible_users",
    "mean_user_recall_at_10",
    "hit_rate_at_10",
    "total_hits",
    "recommendation_availability"
).show(truncate=False)

print("=== COMPARISON WITH MULTI-PRODUCT CO-OCCURRENCE ===")
multi_product_comparison = (
    multi_product_cooc_summary.select(
        "model_name",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "recommendation_availability"
    )
    .unionByName(
        multi_product_seq_summary.select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "recommendation_availability"
        )
    )
)

multi_product_comparison.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)


# COMMAND ----------

## 7. build multi-producr hybrid recommender

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Keep the top-10 personalized lists from each model.
cooc_ranked = multi_product_cooc_user_recs.select(
    "user_id",
    "recommended_product_id",
    F.col("recommendation_rank").alias("cooc_rank")
)

seq_ranked = multi_product_seq_user_recs.select(
    "user_id",
    "recommended_product_id",
    F.col("recommendation_rank").alias("seq_rank")
)

# Combine candidates from both sources.
hybrid_candidates = (
    cooc_ranked
    .join(
        seq_ranked,
        ["user_id", "recommended_product_id"],
        "full_outer"
    )
    .withColumn(
        "cooc_score",
        F.when(
            F.col("cooc_rank").isNotNull(),
            F.lit(1.0) / (F.lit(60.0) + F.col("cooc_rank"))
        ).otherwise(F.lit(0.0))
    )
    .withColumn(
        "seq_score",
        F.when(
            F.col("seq_rank").isNotNull(),
            F.lit(1.0) / (F.lit(60.0) + F.col("seq_rank"))
        ).otherwise(F.lit(0.0))
    )
    .withColumn(
        "rrf_score",
        F.col("cooc_score") + F.col("seq_score")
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

hybrid_rank_window = Window.partitionBy("user_id").orderBy(
    F.col("rrf_score").desc(),
    F.col("recommended_product_id").asc()
)

multi_product_hybrid_user_recs = (
    hybrid_candidates
    .withColumn(
        "recommendation_rank",
        F.row_number().over(hybrid_rank_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .select(
        "user_id",
        "recommended_product_id",
        "rrf_score",
        "cooc_rank",
        "seq_rank",
        "source_models",
        "recommendation_rank"
    )
)

print("=== MULTI-PRODUCT HYBRID SUMMARY ===")
multi_product_hybrid_user_recs.agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("user_id").alias("users_with_recommendations"),
    F.countDistinct("recommended_product_id").alias(
        "distinct_recommended_products"
    )
).show(truncate=False)

print("=== SOURCE MODEL CONTRIBUTIONS ===")
multi_product_hybrid_user_recs.groupBy("source_models").count().show(
    truncate=False
)

print("=== SAMPLE HYBRID RECOMMENDATIONS ===")
display(
    multi_product_hybrid_user_recs
    .filter(F.col("user_id") == 434715713)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

## 8. Evaluate multi product hybrid

from pyspark.sql import functions as F

# Create one recommendation set per user.
multi_product_hybrid_rec_sets = (
    multi_product_hybrid_user_recs
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

# Keep all eligible users, including those without recommendations.
multi_product_hybrid_user_evaluation = (
    eligible_users
    .select("user_id", "target_products", "target_count")
    .join(multi_product_hybrid_rec_sets, "user_id", "left")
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

multi_product_hybrid_summary = (
    multi_product_hybrid_user_evaluation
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
    .withColumn("model_name", F.lit("multi_product_hybrid_rrf"))
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
)

print("=== M13 MULTI-PRODUCT HYBRID EVALUATION ===")
multi_product_hybrid_summary.select(
    "model_name",
    "eligible_users",
    "mean_user_recall_at_10",
    "hit_rate_at_10",
    "total_hits",
    "recommendation_availability"
).show(truncate=False)

# Compare all three multi-product strategies.
m13_comparison = (
    multi_product_cooc_summary.select(
        "model_name",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "recommendation_availability"
    )
    .unionByName(
        multi_product_seq_summary.select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "recommendation_availability"
        )
    )
    .unionByName(
        multi_product_hybrid_summary.select(
            "model_name",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "recommendation_availability"
        )
    )
)

print("=== M13 MULTI-PRODUCT MODEL COMPARISON ===")
m13_comparison.orderBy(
    F.desc("mean_user_recall_at_10")
).show(truncate=False)


# COMMAND ----------

##9. persist the evaluation results

from pyspark.sql import functions as F

# Combine the three M13 aggregate evaluation summaries.
m13_summary_final = (
    multi_product_cooc_summary
    .select(
        "model_name",
        "eligible_users",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "total_hits",
        "recommendation_availability",
        "k",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive"
    )
    .unionByName(
        multi_product_seq_summary.select(
            "model_name",
            "eligible_users",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits",
            "recommendation_availability",
            "k",
            "context_start",
            "context_end_exclusive",
            "target_start",
            "target_end_exclusive"
        )
    )
    .unionByName(
        multi_product_hybrid_summary.select(
            "model_name",
            "eligible_users",
            "mean_user_recall_at_10",
            "hit_rate_at_10",
            "total_hits",
            "recommendation_availability",
            "k",
            "context_start",
            "context_end_exclusive",
            "target_start",
            "target_end_exclusive"
        )
    )
    .withColumn("context_strategy", F.lit("last_10_distinct_viewed_products"))
)

# Add model names and context metadata to user-level results.
def add_m13_metadata(df, model_name):
    return (
        df.withColumn("model_name", F.lit(model_name))
        .withColumn("k", F.lit(10))
        .withColumn("context_strategy", F.lit("last_10_distinct_viewed_products"))
        .withColumn("context_start", F.lit("2019-10-25"))
        .withColumn("context_end_exclusive", F.lit("2019-10-29"))
        .withColumn("target_start", F.lit("2019-10-29"))
        .withColumn("target_end_exclusive", F.lit("2019-11-01"))
    )

m13_user_evaluation_final = (
    add_m13_metadata(
        multi_product_user_evaluation,
        "multi_product_cooccurrence"
    )
    .unionByName(
        add_m13_metadata(
            multi_product_seq_user_evaluation,
            "multi_product_sequential"
        )
    )
    .unionByName(
        add_m13_metadata(
            multi_product_hybrid_user_evaluation,
            "multi_product_hybrid_rrf"
        )
    )
)

summary_table = (
    "ecommerce_intelligence.gold."
    "multi_product_recommendation_evaluation"
)
user_table = (
    "ecommerce_intelligence.gold."
    "multi_product_recommendation_user_evaluation"
)

(
    m13_summary_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(summary_table)
)

(
    m13_user_evaluation_final.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(user_table)
)

print("Saved aggregate evaluation:", summary_table)
print("Saved user-level evaluation:", user_table)

print("=== PERSISTENCE VERIFICATION ===")
print("Aggregate rows:", spark.table(summary_table).count())
print("User-level rows:", spark.table(user_table).count())

spark.table(summary_table).select(
    "model_name",
    "eligible_users",
    "mean_user_recall_at_10",
    "hit_rate_at_10",
    "total_hits",
    "recommendation_availability"
).orderBy(F.desc("mean_user_recall_at_10")).show(truncate=False)


# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

