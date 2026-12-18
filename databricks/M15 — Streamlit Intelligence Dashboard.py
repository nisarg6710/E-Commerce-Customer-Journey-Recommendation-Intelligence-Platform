# Databricks notebook source
## 1. Validate the gold data sources
from pyspark.sql import functions as F

dashboard_tables = [
    "ecommerce_intelligence.gold.daily_performance",
    "ecommerce_intelligence.gold.product_performance",
    "ecommerce_intelligence.gold.category_performance",
    "ecommerce_intelligence.gold.customer_journey_funnel",
    "ecommerce_intelligence.gold.customer_segment_profiles",
    "ecommerce_intelligence.gold.standardized_recommendation_evaluation",
    "ecommerce_intelligence.gold.context_aware_recommendation_evaluation",
]

print("=== M15: DASHBOARD DATA SOURCE VALIDATION ===")

for table_name in dashboard_tables:
    print(f"\n{'=' * 75}")
    print(f"TABLE: {table_name}")

    try:
        df = spark.table(table_name)
        print("Status: AVAILABLE")
        print("Rows:", df.count())
        print("Columns:", df.columns)
    except Exception as e:
        print("Status: ERROR")
        print(str(e)[:500])

# COMMAND ----------

## 2. Inspect the business metrics
from pyspark.sql import functions as F

print("=== 1. CUSTOMER JOURNEY FUNNEL ===")

funnel_df = spark.table(
    "ecommerce_intelligence.gold.customer_journey_funnel"
)

display(
    funnel_df.orderBy(
        "entity_level",
        "metric_name"
    )
)

print("=== 2. CUSTOMER SEGMENT PROFILES ===")

segment_df = spark.table(
    "ecommerce_intelligence.gold.customer_segment_profiles"
)

display(
    segment_df.select(
        "cluster",
        "customers",
        "percentage",
        "avg_sessions",
        "avg_events",
        "avg_views",
        "avg_carts",
        "avg_purchases",
        "avg_purchase_to_view_ratio"
    ).orderBy("cluster")
)

print("=== 3. STANDARDIZED RECOMMENDATION MODEL METRICS ===")

recommendation_df = spark.table(
    "ecommerce_intelligence.gold.standardized_recommendation_evaluation"
)

display(
    recommendation_df.select(
        "model_name",
        "eligible_users",
        "mean_user_recall_at_10",
        "hit_rate_at_10",
        "recommendation_availability",
        "distinct_products",
        "catalog_coverage_pct"
    ).orderBy(F.desc("mean_user_recall_at_10"))
)

# COMMAND ----------

## 1. verify recommendation assets
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    LongType,
)

recommendation_tables = [
    "multi_product_recommendation_evaluation",
    "multi_product_recommendation_user_evaluation",
    "context_aware_recommendation_evaluation",
    "standardized_recommendation_evaluation",
    "hybrid_product_recommendations_train_oct2019",
    "sequential_product_recommendations_train_oct2019",
    "product_cooccurrence_recommendations_train_oct2019",
]

results = []

for table_name in recommendation_tables:
    full_name = f"ecommerce_intelligence.gold.{table_name}"

    try:
        row_count = spark.table(full_name).count()
        results.append(
            (table_name, "AVAILABLE", row_count, "")
        )
    except Exception as e:
        results.append(
            (table_name, "ERROR", None, str(e)[:300])
        )

verification_schema = StructType([
    StructField("table_name", StringType(), False),
    StructField("status", StringType(), False),
    StructField("row_count", LongType(), True),
    StructField("error_details", StringType(), False),
])

verification_df = spark.createDataFrame(
    results,
    schema=verification_schema,
)

display(verification_df.orderBy("table_name"))

# COMMAND ----------

## 2. Validate evaluation result and recommendation quality
from pyspark.sql import functions as F

EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_evaluation"
)

USER_EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_user_evaluation"
)

# 1. Load aggregate and user-level evaluation tables
eval_df = spark.table(EVAL_TABLE)
user_eval_df = spark.table(USER_EVAL_TABLE)

print("=== AGGREGATE EVALUATION ===")
display(eval_df.orderBy("model_name"))

print("=== USER-LEVEL EVALUATION SCHEMA ===")
user_eval_df.printSchema()

# 2. Check expected model coverage
print("=== MODEL COVERAGE ===")
display(
    eval_df.groupBy("model_name")
    .agg(
        F.count("*").alias("rows"),
        F.sum("eligible_users").alias("eligible_users"),
        F.min("mean_user_recall_at_10").alias("min_recall"),
        F.max("mean_user_recall_at_10").alias("max_recall"),
    )
    .orderBy("model_name")
)

# 3. Check duplicate aggregate rows
print("=== DUPLICATE MODEL ROWS ===")
display(
    eval_df.groupBy("model_name")
    .count()
    .filter(F.col("count") > 1)
)

# 4. Verify user-level evaluation availability
print("=== USER-LEVEL ROW COUNT ===")
print("Rows:", user_eval_df.count())

print("=== NULL COUNTS IN USER-LEVEL EVALUATION ===")
display(
    user_eval_df.select([
        F.sum(F.col(c).isNull().cast("long")).alias(c)
        for c in user_eval_df.columns
    ])
)

# COMMAND ----------

## 3. Verify user level evaluation integrity:-
from pyspark.sql import functions as F

USER_EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_user_evaluation"
)

user_eval = spark.table(USER_EVAL_TABLE)

# 1. Check user-model uniqueness
print("=== DUPLICATE USER-MODEL PAIRS ===")

display(
    user_eval
    .groupBy("user_id", "model_name")
    .count()
    .filter(F.col("count") > 1)
)

# 2. Check model-level user counts
print("=== USERS PER MODEL ===")

display(
    user_eval.groupBy("model_name")
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("user_id").alias("unique_users"),
        F.sum(F.when(F.col("user_id").isNull(), 1).otherwise(0))
         .alias("null_user_ids"),
    )
    .orderBy("model_name")
)

# 3. Validate metric ranges and required fields
print("=== INVALID METRICS / REQUIRED FIELDS ===")

display(
    user_eval.groupBy("model_name")
    .agg(
        F.sum(
            F.when(
                F.col("recall_at_10").isNull()
                | (F.col("recall_at_10") < 0)
                | (F.col("recall_at_10") > 1),
                1
            ).otherwise(0)
        ).alias("invalid_recall_rows"),
        F.sum(
            F.when(
                F.col("hits").isNull()
                | (F.col("hits") < 0)
                | (F.col("hits") > F.col("k")),
                1
            ).otherwise(0)
        ).alias("invalid_hit_rows"),
        F.sum(
            F.when(
                F.col("target_count").isNull()
                | (F.col("target_count") < 0)
                | F.col("recommended_products").isNull(),
                1
            ).otherwise(0)
        ).alias("invalid_required_field_rows"),
        F.sum(
            F.when(
                F.col("recall_at_10")
                != F.when(
                    F.col("target_count") > 0,
                    F.col("hits") / F.col("target_count")
                ).otherwise(0.0),
                1
            ).otherwise(0)
        ).alias("recall_consistency_mismatches"),
    )
    .orderBy("model_name")
)

# 4. Reconcile user-level metrics against aggregate metrics
print("=== USER-LEVEL VS AGGREGATE METRICS ===")

user_summary = (
    user_eval.groupBy("model_name")
    .agg(
        F.count("*").alias("user_rows"),
        F.avg("recall_at_10").alias("recomputed_recall"),
        F.avg(
            F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
        ).alias("recomputed_hit_rate"),
        F.avg(
            F.when(F.col("has_recommendations"), 1.0).otherwise(0.0)
        ).alias("recomputed_availability"),
        F.sum("hits").alias("summed_hits"),
    )
)

aggregate_summary = spark.table(
    "ecommerce_intelligence.gold.standardized_recommendation_evaluation"
).select(
    "model_name",
    F.col("mean_user_recall_at_10").alias("stored_recall"),
    F.col("hit_rate_at_10").alias("stored_hit_rate"),
    F.col("recommendation_availability").alias("stored_availability"),
    F.col("total_hits").alias("stored_hits"),
)

display(
    user_summary.join(aggregate_summary, "model_name", "inner")
    .withColumn(
        "recall_difference",
        F.abs(F.col("recomputed_recall") - F.col("stored_recall"))
    )
    .withColumn(
        "hit_rate_difference",
        F.abs(F.col("recomputed_hit_rate") - F.col("stored_hit_rate"))
    )
    .withColumn(
        "availability_difference",
        F.abs(
            F.col("recomputed_availability")
            - F.col("stored_availability")
        )
    )
    .orderBy("model_name")
)

# COMMAND ----------

## 4: Verify recommendation-list integrity
from pyspark.sql import functions as F
from pyspark.sql import types as T

USER_EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_user_evaluation"
)

user_eval = spark.table(USER_EVAL_TABLE)

# Convert arrays to comparable sets for overlap checks.
checked = (
    user_eval
    .withColumn(
        "recommendation_count",
        F.coalesce(F.size("recommended_products"), F.lit(0))
    )
    .withColumn(
        "target_count_actual",
        F.coalesce(F.size("target_products"), F.lit(0))
    )
    .withColumn(
        "duplicate_recommendation_count",
        F.col("recommendation_count")
        - F.size(F.array_distinct("recommended_products"))
    )
    .withColumn(
        "target_recommendation_overlap",
        F.size(
            F.array_intersect(
                F.coalesce(
                    F.col("recommended_products"),
                    F.array().cast("array<bigint>")
                ),
                F.coalesce(
                    F.col("target_products"),
                    F.array().cast("array<bigint>")
                )
            )
        )
    )
)

print("=== RECOMMENDATION LIST INTEGRITY BY MODEL ===")

display(
    checked.groupBy("model_name")
    .agg(
        F.count("*").alias("users"),
        F.max("recommendation_count").alias("max_recommendations"),
        F.sum(
            F.when(F.col("recommendation_count") > F.col("k"), 1)
             .otherwise(0)
        ).alias("users_exceeding_k"),
        F.sum(
            F.when(F.col("duplicate_recommendation_count") > 0, 1)
             .otherwise(0)
        ).alias("users_with_duplicate_recommendations"),
        F.sum(
            F.when(F.col("target_recommendation_overlap") > 0, 1)
             .otherwise(0)
        ).alias("users_with_target_overlap"),
        F.sum(
            F.when(
                F.col("recommendation_count") == 0,
                1
            ).otherwise(0)
        ).alias("users_without_recommendations"),
        F.sum(
            F.when(
                F.col("target_count") != F.col("target_count_actual"),
                1
            ).otherwise(0)
        ).alias("target_count_mismatches")
    )
    .orderBy("model_name")
)

# COMMAND ----------

## 5: Check whether recommendation generation used future information
from pyspark.sql import functions as F

USER_EVAL_TABLE = (
    "ecommerce_intelligence.gold."
    "standardized_recommendation_user_evaluation"
)

user_eval = spark.table(USER_EVAL_TABLE)

print("=== EVALUATION WINDOWS BY MODEL ===")

display(
    user_eval.groupBy(
        "model_name",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive",
        "evaluation_protocol",
        "k",
    )
    .agg(
        F.count("*").alias("rows"),
        F.min("recall_at_10").alias("min_recall"),
        F.max("recall_at_10").alias("max_recall"),
    )
    .orderBy("model_name")
)

print("=== CONTEXT / TARGET WINDOW VALIDATION ===")

display(
    user_eval.select(
        "model_name",
        "context_start",
        "context_end_exclusive",
        "target_start",
        "target_end_exclusive",
    )
    .distinct()
    .withColumn(
        "context_precedes_target",
        F.col("context_end_exclusive") <= F.col("target_start")
    )
    .withColumn(
        "expected_context_window",
        (F.col("context_start") == "2019-10-25")
        & (F.col("context_end_exclusive") == "2019-10-29")
    )
    .withColumn(
        "expected_target_window",
        (F.col("target_start") == "2019-10-29")
        & (F.col("target_end_exclusive") == "2019-11-01")
    )
    .orderBy("model_name")
)

# COMMAND ----------

## 6. Verify training table availability and meta-data
from pyspark.sql import functions as F

training_tables = [
    "ecommerce_intelligence.gold.product_popularity_train_oct2019",
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.hybrid_product_recommendations_train_oct2019",
]

results = []

for table_name in training_tables:
    try:
        df = spark.table(table_name)

        results.append(
            (
                table_name,
                "AVAILABLE",
                len(df.columns),
                ", ".join(df.columns),
            )
        )
    except Exception as e:
        results.append(
            (
                table_name,
                "ERROR",
                None,
                str(e)[:300],
            )
        )

schema = T.StructType([
    T.StructField("table_name", T.StringType(), False),
    T.StructField("status", T.StringType(), False),
    T.StructField("column_count", T.IntegerType(), True),
    T.StructField("columns_or_error", T.StringType(), True),
])

training_table_check = spark.createDataFrame(results, schema)

display(training_table_check.orderBy("table_name"))

# COMMAND ----------

## 7. inspect training period metadata
training_tables = [
    "ecommerce_intelligence.gold.product_popularity_train_oct2019",
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019",
    "ecommerce_intelligence.gold.hybrid_product_recommendations_train_oct2019",
]

for table_name in training_tables:
    print(f"\n{'=' * 80}")
    print(f"TABLE: {table_name}")
    print("=" * 80)

    df = spark.table(table_name)

    print("Schema:")
    df.printSchema()

    print("Sample records:")
    display(df.limit(5))

# COMMAND ----------

## 8. Verify training metadata and table integrity
from pyspark.sql import functions as F

training_tables = {
    "popularity": (
        "ecommerce_intelligence.gold."
        "product_popularity_train_oct2019"
    ),
    "cooccurrence": (
        "ecommerce_intelligence.gold."
        "product_cooccurrence_recommendations_train_oct2019"
    ),
    "sequential": (
        "ecommerce_intelligence.gold."
        "sequential_product_recommendations_train_oct2019"
    ),
    "hybrid": (
        "ecommerce_intelligence.gold."
        "hybrid_product_recommendations_train_oct2019"
    ),
}

# 1. Verify sequential training-period metadata.
seq = spark.table(training_tables["sequential"])

print("=== SEQUENTIAL TRAINING PERIODS ===")
display(
    seq.groupBy("training_period")
    .agg(
        F.count("*").alias("rows"),
        F.min("recommendation_rank").alias("min_rank"),
        F.max("recommendation_rank").alias("max_rank"),
        F.countDistinct("source_product_id").alias("source_products"),
    )
    .orderBy("training_period")
)

# 2. Check key and ranking integrity across all tables.
checks = []

for model, table_name in training_tables.items():
    df = spark.table(table_name)

    if model == "popularity":
        source_col = "product_id"
        target_col = None
        rank_col = "popularity_rank"
    else:
        source_col = "source_product_id"
        target_col = "recommended_product_id"
        rank_col = "recommendation_rank"

    row_count = df.count()

    null_source = df.filter(F.col(source_col).isNull()).count()
    null_rank = df.filter(F.col(rank_col).isNull()).count()

    duplicate_keys = (
        df.groupBy(
            [source_col] if target_col is None
            else [source_col, target_col]
        )
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    invalid_rank = df.filter(
        (F.col(rank_col) < 1) | (F.col(rank_col) > 10)
    ).count()

    if target_col:
        null_target = df.filter(F.col(target_col).isNull()).count()
        self_recommendations = df.filter(
            F.col(source_col) == F.col(target_col)
        ).count()
    else:
        null_target = 0
        self_recommendations = 0

    checks.append((
        model,
        row_count,
        null_source,
        null_target,
        null_rank,
        duplicate_keys,
        invalid_rank,
        self_recommendations,
    ))

check_schema = [
    "model",
    "rows",
    "null_source",
    "null_target",
    "null_rank",
    "duplicate_keys",
    "ranks_outside_1_to_10",
    "self_recommendations",
]

print("=== TRAINING TABLE INTEGRITY ===")
display(
    spark.createDataFrame(checks, check_schema)
    .orderBy("model")
)

# COMMAND ----------

## Verify training period boundries
from pyspark.sql import functions as F

seq_table = (
    "ecommerce_intelligence.gold."
    "sequential_product_recommendations_train_oct2019"
)

seq = spark.table(seq_table)

print("=== EXACT SEQUENTIAL TRAINING PERIOD ===")
display(
    seq.select("training_period")
    .distinct()
)

print("=== POPULARITY RANK DISTRIBUTION ===")
pop = spark.table(
    "ecommerce_intelligence.gold.product_popularity_train_oct2019"
)

display(
    pop.agg(
        F.count("*").alias("total_products"),
        F.sum(
            F.when(F.col("popularity_rank") <= 10, 1).otherwise(0)
        ).alias("top_10_products"),
        F.min("popularity_rank").alias("min_rank"),
        F.max("popularity_rank").alias("max_rank"),
    )
)

print("=== RECOMMENDATION RANKS BY SOURCE PRODUCT ===")
for label, table_name in [
    (
        "Co-occurrence",
        "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019",
    ),
    (
        "Hybrid",
        "ecommerce_intelligence.gold.hybrid_product_recommendations_train_oct2019",
    ),
    (
        "Sequential",
        seq_table,
    ),
]:
    df = spark.table(table_name)

    display(
        df.groupBy("source_product_id")
        .agg(
            F.count("*").alias("recommendation_count"),
            F.min("recommendation_rank").alias("min_rank"),
            F.max("recommendation_rank").alias("max_rank"),
        )
        .agg(
            F.count("*").alias("source_products"),
            F.min("recommendation_count").alias("min_recommendations"),
            F.max("recommendation_count").alias("max_recommendations"),
            F.sum(
                F.when(F.col("max_rank") > 10, 1).otherwise(0)
            ).alias("sources_with_rank_above_10"),
        )
        .withColumn("model", F.lit(label))
        .select(
            "model",
            "source_products",
            "min_recommendations",
            "max_recommendations",
            "sources_with_rank_above_10",
        )
    )

# COMMAND ----------

## Inspect the stored training period string
seq = spark.table(
    "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019"
)

training_periods = [
    row["training_period"]
    for row in seq.select("training_period").distinct().collect()
]

for period in training_periods:
    print(repr(period))

# COMMAND ----------

## 9. Verify source data's training cutoff
from pyspark.sql import functions as F

SOURCE_TABLE = "ecommerce_intelligence.silver.clickstream_events"

events = spark.table(SOURCE_TABLE)

print("=== SOURCE EVENT SCHEMA ===")
events.printSchema()

print("=== SOURCE EVENT DATE RANGE ===")
display(
    events.agg(
        F.min("event_time").alias("first_event"),
        F.max("event_time").alias("last_event"),
        F.count("*").alias("total_events"),
    )
)

print("=== EVENT COUNTS BY DAY: OCTOBER 24–29 ===")
display(
    events
    .filter(
        (F.to_date("event_time") >= F.lit("2019-10-24"))
        & (F.to_date("event_time") <= F.lit("2019-10-29"))
    )
    .groupBy(F.to_date("event_time").alias("event_date"))
    .agg(F.count("*").alias("events"))
    .orderBy("event_date")
)

# COMMAND ----------

## 10. Inspect recommendation table history
training_tables = {
    "popularity": (
        "ecommerce_intelligence.gold.product_popularity_train_oct2019"
    ),
    "cooccurrence": (
        "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019"
    ),
    "sequential": (
        "ecommerce_intelligence.gold.sequential_product_recommendations_train_oct2019"
    ),
    "hybrid": (
        "ecommerce_intelligence.gold.hybrid_product_recommendations_train_oct2019"
    ),
}

for model, table_name in training_tables.items():
    print(f"\n{'=' * 25} {model.upper()} {'=' * 25}")

    try:
        history = spark.sql(
            f"DESCRIBE HISTORY {table_name}"
        )

        display(
            history.select(
                "version",
                "timestamp",
                "operation",
                "operationParameters",
                "operationMetrics",
                "userName",
            ).limit(5)
        )
    except Exception as e:
        print("History unavailable:", str(e)[:300])

# COMMAND ----------

## 1. Inspect databricks query history
from pyspark.sql import functions as F

print("=== RECENT QUERY HISTORY FOR RECOMMENDATION TABLES ===")

try:
    history = spark.sql("DESCRIBE HISTORY ecommerce_intelligence.gold.product_popularity_train_oct2019")
    print("Delta history is available, but it does not expose the original SELECT statement.")
except Exception as e:
    print(str(e)[:300])

print(
    """
Next, open Databricks Query History in the workspace UI:
1. Open SQL > Query History (or Query history from the sidebar).
2. Search for:
   - product_popularity_train_oct2019
   - product_cooccurrence_recommendations_train_oct2019
   - sequential_product_recommendations_train_oct2019
   - hybrid_product_recommendations_train_oct2019
3. Open the relevant CREATE OR REPLACE TABLE AS SELECT statements.
4. Check the source filters and date boundaries.
"""
)

# COMMAND ----------

from pyspark.sql import functions as F

CONTEXT_TABLE = (
    "ecommerce_intelligence.gold."
    "context_aware_recommendation_evaluation"
)

context_df = spark.table(CONTEXT_TABLE)

print("=== CONTEXT-AWARE EVALUATION SUMMARY ===")

display(
    context_df
    .orderBy(
        "context_size_group",
        F.desc("mean_recall_at_10")
    )
)

print("=== MODEL COVERAGE BY CONTEXT GROUP ===")

display(
    context_df
    .groupBy("context_size_group")
    .agg(
        F.count("*").alias("model_rows"),
        F.countDistinct("model_name").alias("distinct_models"),
        F.min("users").alias("min_users"),
        F.max("users").alias("max_users")
    )
    .orderBy("context_size_group")
)

print("=== METRIC VALIDATION ===")

display(
    context_df
    .groupBy("model_name")
    .agg(
        F.count("*").alias("context_groups"),
        F.sum(
            F.when(
                F.col("mean_recall_at_10").isNull()
                | (F.col("mean_recall_at_10") < 0)
                | (F.col("mean_recall_at_10") > 1),
                1
            ).otherwise(0)
        ).alias("invalid_recall_rows"),
        F.sum(
            F.when(
                F.col("hit_rate").isNull()
                | (F.col("hit_rate") < 0)
                | (F.col("hit_rate") > 1),
                1
            ).otherwise(0)
        ).alias("invalid_hit_rate_rows"),
        F.sum(
            F.when(
                F.col("recommendation_availability").isNull()
                | (F.col("recommendation_availability") < 0)
                | (F.col("recommendation_availability") > 1),
                1
            ).otherwise(0)
        ).alias("invalid_availability_rows")
    )
    .orderBy("model_name")
)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

