# Databricks notebook source
## 1. inspect the persited evaluation data

from pyspark.sql import functions as F

USER_EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "multi_product_recommendation_user_evaluation"
)

m14_user_eval = spark.table(USER_EVAL_TABLE)

print("=== M13 USER-LEVEL EVALUATION SCHEMA ===")
m14_user_eval.printSchema()

print("=== ROW COUNT ===")
print("Rows:", m14_user_eval.count())

print("=== SAMPLE RECORDS ===")
display(m14_user_eval.limit(5))

print("=== AVAILABLE CONTEXT FIELDS ===")
context_fields = [
    field.name
    for field in m14_user_eval.schema.fields
    if any(
        term in field.name.lower()
        for term in ["context", "product_count", "model_name", "recall", "hit"]
    )
]
print(context_fields)


# COMMAND ----------

## 2. Calculate customer context sizes
from pyspark.sql import functions as F

EVENTS_TABLE = "ecommerce_intelligence.silver.sessionized_clickstream_events"

# Reconstruct the M13 context window: Oct 25–28, 2019.
# Count distinct products viewed by each user.
context_counts = (
    spark.table(EVENTS_TABLE)
    .filter(
        (F.col("event_type") == "view") &
        (F.col("event_time") >= F.to_timestamp(F.lit("2019-10-25 00:00:00"))) &
        (F.col("event_time") < F.to_timestamp(F.lit("2019-10-29 00:00:00"))) &
        F.col("user_id").isNotNull() &
        F.col("product_id").isNotNull()
    )
    .groupBy("user_id")
    .agg(F.countDistinct("product_id").alias("context_product_count"))
)

# Keep the same eligible users present in the M13 evaluation.
eligible_users = m14_user_eval.select("user_id").distinct()

context_counts = context_counts.join(
    eligible_users,
    on="user_id",
    how="inner"
)

context_counts = context_counts.withColumn(
    "context_size_group",
    F.when(F.col("context_product_count") == 1, "1")
     .when(F.col("context_product_count").between(2, 3), "2-3")
     .when(F.col("context_product_count").between(4, 5), "4-5")
     .when(F.col("context_product_count").between(6, 10), "6-10")
     .otherwise("11+")
)

print("=== CONTEXT-SIZE DISTRIBUTION ===")

display(
    context_counts
    .groupBy("context_size_group")
    .agg(
        F.countDistinct("user_id").alias("users"),
        F.round(F.avg("context_product_count"), 2).alias("avg_products"),
        F.min("context_product_count").alias("min_products"),
        F.max("context_product_count").alias("max_products")
    )
    .withColumn(
        "group_order",
        F.when(F.col("context_size_group") == "1", 1)
         .when(F.col("context_size_group") == "2-3", 2)
         .when(F.col("context_size_group") == "4-5", 3)
         .when(F.col("context_size_group") == "6-10", 4)
         .otherwise(5)
    )
    .orderBy("group_order")
    .drop("group_order")
)

print("Eligible users:", eligible_users.count())
print("Users with reconstructed context:", context_counts.select("user_id").distinct().count())

# COMMAND ----------

## 3. Compare models by context size
from pyspark.sql import functions as F

# Attach context-size groups to the existing M13 user-level evaluations.
m14_context_evaluation = (
    m14_user_eval
    .join(
        context_counts.select("user_id", "context_product_count", "context_size_group"),
        on="user_id",
        how="inner"
    )
)

# Aggregate metrics separately for each model and context-size group.
m14_cohort_metrics = (
    m14_context_evaluation
    .groupBy("context_size_group", "model_name")
    .agg(
        F.countDistinct("user_id").alias("users"),
        F.round(F.avg("recall_at_10"), 4).alias("mean_recall_at_10"),
        F.round(
            F.avg(F.when(F.col("hits") > 0, 1.0).otherwise(0.0)), 4
        ).alias("hit_rate"),
        F.round(F.avg(F.col("has_recommendations").cast("double")), 4)
         .alias("recommendation_availability"),
        F.round(F.avg("target_count"), 4).alias("avg_target_products"),
        F.sum("hits").alias("total_hits")
    )
    .withColumn(
        "group_order",
        F.when(F.col("context_size_group") == "1", 1)
         .when(F.col("context_size_group") == "2-3", 2)
         .when(F.col("context_size_group") == "4-5", 3)
         .when(F.col("context_size_group") == "6-10", 4)
         .otherwise(5)
    )
    .orderBy("group_order", "mean_recall_at_10", ascending=[True, False])
    .drop("group_order")
)

print("=== M14: RECOMMENDATION PERFORMANCE BY CONTEXT SIZE ===")
display(m14_cohort_metrics)

# COMMAND ----------

## 4. Persist the cohort results in gold
from pyspark.sql import functions as F

M14_TABLE = (
    "ecommerce_intelligence.gold."
    "context_aware_recommendation_evaluation"
)

(
    m14_cohort_metrics
    .withColumn("evaluation_period", F.lit("2019-10-29 to 2019-10-31"))
    .withColumn("context_period", F.lit("2019-10-25 to 2019-10-28"))
    .withColumn("evaluation_k", F.lit(10))
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(M14_TABLE)
)

print("Saved:", M14_TABLE)

saved_metrics = spark.table(M14_TABLE)

print("Rows:", saved_metrics.count())
display(
    saved_metrics.orderBy(
        F.when(F.col("context_size_group") == "1", 1)
         .when(F.col("context_size_group") == "2-3", 2)
         .when(F.col("context_size_group") == "4-5", 3)
         .when(F.col("context_size_group") == "6-10", 4)
         .otherwise(5),
        F.col("mean_recall_at_10").desc()
    )
)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

