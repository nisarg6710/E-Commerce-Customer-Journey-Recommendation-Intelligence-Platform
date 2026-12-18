# Databricks notebook source
##We'll first verify the event sequence data and the existing M9 evaluation artifacts before choosing the transition logic.

from pyspark.sql import functions as F
from pyspark.sql.window import Window

EVENTS_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

M9_RECOMMENDATIONS_TABLE = (
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations"
)

M9_EVALUATION_TABLE = (
    "ecommerce_intelligence.gold.recommendation_baseline_evaluation"
)

events_df = spark.table(EVENTS_TABLE)

print("=== EVENT SCHEMA ===")
events_df.printSchema()

print("=== M9 BASELINE TABLE ===")
spark.table(M9_RECOMMENDATIONS_TABLE).printSchema()

print("=== M9 EVALUATION SUMMARY ===")
spark.table(M9_EVALUATION_TABLE).show(truncate=False)

# Inspect sessions containing multiple distinct viewed products.
view_events = (
    events_df
    .filter(
        (F.col("event_type") == "view")
        & F.col("derived_session_id").isNotNull()
        & F.col("product_id").isNotNull()
        & F.col("event_time").isNotNull()
    )
    .select(
        "derived_session_id",
        "user_id",
        "event_time",
        "product_id"
    )
)

session_view_summary = (
    view_events
    .groupBy("derived_session_id")
    .agg(
        F.count("*").alias("view_events"),
        F.countDistinct("product_id").alias("distinct_products"),
        F.countDistinct("user_id").alias("distinct_users")
    )
)

print("=== SESSION SEQUENCE PROFILE ===")
session_view_summary.agg(
    F.count("*").alias("sessions_with_views"),
    F.avg("view_events").alias("avg_view_events"),
    F.avg("distinct_products").alias("avg_distinct_products"),
    F.sum(
        F.when(F.col("distinct_products") >= 2, 1).otherwise(0)
    ).alias("sessions_with_multiple_products"),
    F.sum(
        F.when(F.col("distinct_users") != 1, 1).otherwise(0)
    ).alias("sessions_not_associated_with_exactly_one_user")
).show(truncate=False)

print("=== EXAMPLE ORDERED VIEW EVENTS ===")
(
    view_events
    .filter(F.col("derived_session_id").isNotNull())
    .orderBy("derived_session_id", "event_time", "product_id")
    .select(
        "derived_session_id",
        "user_id",
        "event_time",
        "product_id"
    )
    .show(20, truncate=False)
)


# COMMAND ----------

## 2. Build ordered product sequences

from pyspark.sql import functions as F
from pyspark.sql.window import Window

TRAIN_END = "2019-10-25"

# Use training-period product views only.
train_views = (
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
        "user_id",
        "event_time",
        "product_id"
    )
)

# Collapse repeated consecutive views of the same product.
sequence_window = Window.partitionBy(
    "derived_session_id"
).orderBy(
    "event_time",
    "product_id"
)

sequenced_views = (
    train_views
    .withColumn(
        "previous_product_id",
        F.lag("product_id").over(sequence_window)
    )
    .filter(
        F.col("previous_product_id").isNull()
        | (F.col("product_id") != F.col("previous_product_id"))
    )
    .drop("previous_product_id")
)

# Re-number the deduplicated sequence within each session.
deduplicated_sequence_window = Window.partitionBy(
    "derived_session_id"
).orderBy(
    "event_time",
    "product_id"
)

sequenced_views = sequenced_views.withColumn(
    "sequence_position",
    F.row_number().over(deduplicated_sequence_window)
)

print("=== TRAINING SEQUENCE COUNTS ===")
print("Raw training view events:", train_views.count())
print("After consecutive-repeat removal:", sequenced_views.count())

print("=== SEQUENCE LENGTH DISTRIBUTION ===")
(
    sequenced_views
    .groupBy("derived_session_id")
    .agg(F.count("*").alias("sequence_length"))
    .agg(
        F.count("*").alias("sessions"),
        F.avg("sequence_length").alias("avg_sequence_length"),
        F.expr("percentile_approx(sequence_length, 0.50)").alias("median_sequence_length"),
        F.sum(
            F.when(F.col("sequence_length") >= 2, 1).otherwise(0)
        ).alias("sessions_with_transitions")
    )
    .show(truncate=False)
)

print("=== EXAMPLE SEQUENCES ===")
(
    sequenced_views
    .filter(F.col("derived_session_id") == "209714031_1")
    .orderBy("sequence_position")
    .select(
        "derived_session_id",
        "sequence_position",
        "event_time",
        "product_id"
    )
    .show(truncate=False)
)


# COMMAND ----------

## 3. Build sequential product transitions

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Order products within each session.
transition_window = (
    Window
    .partitionBy("derived_session_id")
    .orderBy("sequence_position")
)

# Generate adjacent product transitions: A -> B, B -> C, etc.
transitions = (
    sequenced_views
    .withColumn(
        "next_product_id",
        F.lead("product_id").over(transition_window)
    )
    .filter(F.col("next_product_id").isNotNull())
    .select(
        "derived_session_id",
        F.col("product_id").alias("source_product_id"),
        F.col("next_product_id").alias("recommended_product_id")
    )
    .filter(
        F.col("source_product_id") != F.col("recommended_product_id")
    )
)

print("=== TRANSITION COUNTS ===")
print("Adjacent transition observations:", transitions.count())

# Count distinct sessions supporting each directed product transition.
transition_support = (
    transitions
    .dropDuplicates([
        "derived_session_id",
        "source_product_id",
        "recommended_product_id"
    ])
    .groupBy("source_product_id", "recommended_product_id")
    .agg(
        F.count("*").alias("supporting_sessions")
    )
    .filter(F.col("supporting_sessions") >= 3)
)

print("=== SUPPORTED TRANSITIONS ===")
print("Transitions with support >= 3:", transition_support.count())

print("=== SUPPORT DISTRIBUTION ===")
transition_support.select(
    F.count("*").alias("supported_transitions"),
    F.countDistinct("source_product_id").alias("source_products"),
    F.avg("supporting_sessions").alias("avg_support"),
    F.expr(
        "percentile_approx(supporting_sessions, 0.50)"
    ).alias("median_support"),
    F.max("supporting_sessions").alias("max_support")
).show(truncate=False)

print("=== EXAMPLE TOP TRANSITIONS ===")
display(
    transition_support
    .orderBy(
        F.desc("supporting_sessions"),
        "source_product_id",
        "recommended_product_id"
    )
    .limit(20)
)


# COMMAND ----------

## rank and persist top-10 recommendations

from pyspark.sql import functions as F
from pyspark.sql.window import Window

recommendation_window = (
    Window
    .partitionBy("source_product_id")
    .orderBy(
        F.desc("supporting_sessions"),
        F.asc("recommended_product_id")
    )
)

sequential_recommendations = (
    transition_support
    .withColumn(
        "recommendation_rank",
        F.row_number().over(recommendation_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
    .withColumn(
        "model_name",
        F.lit("sequential_transition_support")
    )
    .withColumn(
        "training_period",
        F.lit("2019-10-01 to 2019-10-24")
    )
    .select(
        "source_product_id",
        "recommended_product_id",
        "supporting_sessions",
        "recommendation_rank",
        "model_name",
        "training_period"
    )
)

target_table = (
    "ecommerce_intelligence.gold."
    "sequential_product_recommendations_train_oct2019"
)

(
    sequential_recommendations
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(target_table)
)

print("Saved table:", target_table)

print("=== TABLE SUMMARY ===")
spark.table(target_table).agg(
    F.count("*").alias("recommendation_rows"),
    F.countDistinct("source_product_id").alias("source_products"),
    F.min("recommendation_rank").alias("min_rank"),
    F.max("recommendation_rank").alias("max_rank")
).show(truncate=False)

print("=== SAMPLE RECOMMENDATIONS ===")
display(
    spark.table(target_table)
    .filter(F.col("source_product_id") == 1005115)
    .orderBy("recommendation_rank")
)


# COMMAND ----------

## 5. Prepare temporal evaluation

from pyspark.sql import functions as F

baseline_table = (
    "ecommerce_intelligence.gold."
    "recommendation_baseline_evaluation"
)

user_evaluation_table = (
    "ecommerce_intelligence.gold."
    "recommendation_baseline_user_evaluation"
)

print("=== M9 AGGREGATE EVALUATION ===")
spark.table(baseline_table).show(truncate=False)

print("=== M9 USER-LEVEL SCHEMA ===")
spark.table(user_evaluation_table).printSchema()

print("=== M9 USER-LEVEL SAMPLE ===")
display(
    spark.table(user_evaluation_table)
    .limit(5)
)

print("=== COHORT AND MODEL COUNTS ===")
spark.table(user_evaluation_table).groupBy(
    "model_name"
).agg(
    F.count("*").alias("user_model_rows"),
    F.countDistinct("user_id").alias("unique_users")
).show(truncate=False)


# COMMAND ----------

## 6. Build sequential recommendation for the evaluation cohort

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

# October 25–28 context: views only.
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
    .select("user_id", "product_id", "event_time", "derived_session_id")
)

# One last-viewed product per user.
# Break timestamp ties deterministically using session ID and product ID.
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
        F.col("product_id").alias("last_viewed_product_id"),
        "event_time"
    )
)

# October 29–31 purchase targets.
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
    .withColumn(
        "target_count",
        F.size("target_products")
    )
)

# Preserve the exact M9 eligible cohort: users with both context views
# and at least one later purchased product.
eligible_users = (
    last_viewed_product
    .join(purchase_targets, "user_id", "inner")
)

print("=== RECONSTRUCTED COHORT ===")
eligible_users.agg(
    F.count("*").alias("eligible_users"),
    F.avg("target_count").alias("avg_distinct_purchase_targets")
).show(truncate=False)

# Load training-only sequential recommendations.
sequential_table = (
    "ecommerce_intelligence.gold."
    "sequential_product_recommendations_train_oct2019"
)

sequential_model = spark.table(sequential_table)

# Recommend the top products following each user's last viewed product.
user_recommendations = (
    eligible_users
    .join(
        sequential_model,
        eligible_users.last_viewed_product_id
        == sequential_model.source_product_id,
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
        "last_viewed_product_id",
        "recommended_product_id",
        "recommendation_rank"
    )
)

print("=== EVALUATION INPUT COUNTS ===")
print("Eligible users:", eligible_users.count())
print(
    "Users with at least one sequential recommendation:",
    user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .select("user_id")
    .distinct()
    .count()
)

print("=== SAMPLE USER RECOMMENDATIONS ===")
display(
    user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .orderBy("user_id", "recommendation_rank")
    .limit(30)
)


# COMMAND ----------

## evaluate recall@10, hitrate@10 and catalog coverage

from pyspark.sql import functions as F

# Collect the recommended products for each user.
# Keep all eligible users, including users with no recommendations.
user_recommendation_sets = (
    user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias(
            "recommended_products"
        )
    )
)

# One evaluation row per eligible user.
sequential_user_evaluation = (
    eligible_users
    .join(user_recommendation_sets, "user_id", "left")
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
        "model_name",
        F.lit("sequential_transition")
    )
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

# Aggregate across the complete eligible cohort.
sequential_evaluation_summary = (
    sequential_user_evaluation
    .agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("hit_rate_at_10"),
        F.sum("hits").alias("total_hits")
    )
    .withColumn("model_name", F.lit("sequential_transition"))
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

# Catalog coverage: distinct recommended products divided by the
# product catalog represented in the eligible users' future targets.
recommended_catalog_count = (
    user_recommendations
    .filter(F.col("recommended_product_id").isNotNull())
    .select("recommended_product_id")
    .distinct()
    .count()
)

target_catalog_count = (
    purchase_targets
    .join(
        eligible_users.select("user_id").distinct(),
        "user_id",
        "inner"
    )
    .select(F.explode("target_products").alias("product_id"))
    .select("product_id")
    .distinct()
    .count()
)

print("=== SEQUENTIAL EVALUATION ===")
sequential_evaluation_summary.show(truncate=False)

print("=== CATALOG COVERAGE ===")
print("Distinct recommended products:", recommended_catalog_count)
print("Distinct target products in eligible cohort:", target_catalog_count)

if target_catalog_count > 0:
    print(
        "Catalog coverage:",
        round(recommended_catalog_count / target_catalog_count, 4)
    )

# Persist the user-level and aggregate evaluation results.
user_eval_table = (
    "ecommerce_intelligence.gold."
    "sequential_recommendation_user_evaluation"
)

summary_table = (
    "ecommerce_intelligence.gold."
    "sequential_recommendation_evaluation"
)

(
    sequential_user_evaluation
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(user_eval_table)
)

(
    sequential_evaluation_summary
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(summary_table)
)

print("Saved user evaluation:", user_eval_table)
print("Saved aggregate evaluation:", summary_table)


# COMMAND ----------

## 8. Correct and verify catalog coverage

from pyspark.sql import functions as F

full_catalog_count = (
    spark.table("ecommerce_intelligence.silver.clickstream_events")
    .filter(F.col("product_id").isNotNull())
    .select("product_id")
    .distinct()
    .count()
)

recommended_catalog_count = (
    spark.table(
        "ecommerce_intelligence.gold."
        "sequential_recommendation_user_evaluation"
    )
    .join(
        eligible_users.select("user_id").distinct(),
        "user_id",
        "inner"
    )
    .select("user_id")
    .join(
        user_recommendations
        .filter(F.col("recommended_product_id").isNotNull())
        .select("user_id", "recommended_product_id")
        .distinct(),
        "user_id",
        "inner"
    )
    .select("recommended_product_id")
    .distinct()
    .count()
)

print("=== CORRECTED CATALOG COVERAGE ===")
print("Full catalog products:", full_catalog_count)
print("Distinct products recommended:", recommended_catalog_count)
print(
    "Catalog coverage (%):",
    round(100 * recommended_catalog_count / full_catalog_count, 4)
)

print("=== PERSISTED TABLE VERIFICATION ===")
for table_name in [
    "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.sequential_recommendation_user_evaluation",
    "ecommerce_intelligence.gold.sequential_recommendation_evaluation"
]:
    print("\nTable:", table_name)
    print("Rows:", spark.table(table_name).count())

spark.table(
    "ecommerce_intelligence.gold.sequential_recommendation_evaluation"
).show(truncate=False)


# COMMAND ----------



# COMMAND ----------

