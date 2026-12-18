# Databricks notebook source
## confirm the source table and inspect their schemas
from pyspark.sql import functions as F

SOURCE_EVENTS = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

SOURCE_SESSIONS = (
    "ecommerce_intelligence.gold.customer_sessions"
)

print("=== SOURCE TABLE CHECK ===")

for table_name in [SOURCE_EVENTS, SOURCE_SESSIONS]:
    print(f"\nTable: {table_name}")

    table_df = spark.table(table_name)

    print("Rows:", table_df.count())
    table_df.printSchema()

# COMMAND ----------

## creates intermediate customer feature DataFrame but does not write a table yet
from pyspark.sql import functions as F

SESSIONS_TABLE = "ecommerce_intelligence.gold.customer_sessions"
EVENTS_TABLE = "ecommerce_intelligence.silver.sessionized_clickstream_events"

sessions_df = spark.table(SESSIONS_TABLE)
events_df = spark.table(EVENTS_TABLE)

# Aggregate customer behavior from the session-level Gold table
customer_session_features = (
    sessions_df
    .groupBy("user_id")
    .agg(
        F.count("*").alias("total_sessions"),
        F.sum("event_count").alias("total_events"),
        F.sum("view_count").alias("total_views"),
        F.sum("cart_count").alias("total_carts"),
        F.sum("purchase_count").alias("total_purchases"),
        F.sum("unique_products").alias("sum_session_unique_products"),
        F.sum("unique_categories").alias("sum_session_unique_categories"),
        F.sum("unique_brands").alias("sum_session_unique_brands"),
        F.avg("avg_observed_price").alias("avg_session_observed_price"),
        F.avg("session_duration_seconds").alias("avg_session_duration_seconds"),
        F.sum(F.col("has_cart").cast("long")).alias("sessions_with_cart"),
        F.sum(F.col("has_purchase").cast("long")).alias("sessions_with_purchase"),
        F.min("session_start").alias("first_seen_at"),
        F.max("session_end").alias("last_seen_at")
    )
)

# Exact customer-level distinct counts from events
customer_exploration = (
    events_df
    .groupBy("user_id")
    .agg(
        F.countDistinct("product_id").alias("distinct_products"),
        F.countDistinct("category_id").alias("distinct_categories"),
        F.countDistinct("brand").alias("distinct_brands"),
        F.countDistinct(F.to_date("event_time")).alias("active_days")
    )
)

# Join both feature sets
customer_features_df = (
    customer_session_features
    .join(customer_exploration, on="user_id", how="inner")
    .withColumn(
        "cart_to_view_ratio",
        F.when(F.col("total_views") > 0,
               F.col("total_carts") / F.col("total_views"))
         .otherwise(0.0)
    )
    .withColumn(
        "purchase_to_view_ratio",
        F.when(F.col("total_views") > 0,
               F.col("total_purchases") / F.col("total_views"))
         .otherwise(0.0)
    )
    .withColumn(
        "sessions_with_cart_ratio",
        F.col("sessions_with_cart") / F.col("total_sessions")
    )
    .withColumn(
        "sessions_with_purchase_ratio",
        F.col("sessions_with_purchase") / F.col("total_sessions")
    )
    .withColumn(
        "events_per_session",
        F.col("total_events") / F.col("total_sessions")
    )
    .withColumn(
        "sessions_per_active_day",
        F.when(F.col("active_days") > 0,
               F.col("total_sessions") / F.col("active_days"))
         .otherwise(0.0)
    )
    .withColumn(
        "observed_activity_span_days",
        F.datediff(F.to_date("last_seen_at"), F.to_date("first_seen_at")) + 1
    )
)

print("=== CUSTOMER FEATURE TABLE PREVIEW ===")
print("Customer rows:", customer_features_df.count())
customer_features_df.show(10, truncate=False)

print("=== FEATURE SCHEMA ===")
customer_features_df.printSchema()

# COMMAND ----------

## validate customer features
from pyspark.sql import functions as F

print("=== CUSTOMER FEATURE QUALITY CHECK ===")

# 1. Check missing values in important numeric features
numeric_features = [
    "total_sessions",
    "total_events",
    "total_views",
    "total_carts",
    "total_purchases",
    "distinct_products",
    "distinct_categories",
    "distinct_brands",
    "active_days",
    "avg_session_observed_price",
    "avg_session_duration_seconds",
    "cart_to_view_ratio",
    "purchase_to_view_ratio",
    "sessions_with_cart_ratio",
    "sessions_with_purchase_ratio",
    "events_per_session",
    "sessions_per_active_day",
    "observed_activity_span_days"
]

missing_exprs = [
    F.sum(
        F.when(F.col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in numeric_features
]

customer_features_df.select(*missing_exprs).show(
    truncate=False
)

# 2. Check basic behavioral distributions
distribution_features = [
    "total_sessions",
    "total_events",
    "total_views",
    "total_carts",
    "total_purchases",
    "distinct_products",
    "active_days",
    "avg_session_duration_seconds",
    "cart_to_view_ratio",
    "purchase_to_view_ratio"
]

print("=== FEATURE DISTRIBUTIONS ===")

customer_features_df.select(
    *[
        F.min(c).alias(f"{c}_min")
        for c in distribution_features
    ],
    *[
        F.expr(f"percentile_approx(`{c}`, array(0.25, 0.50, 0.75, 0.95, 0.99), 10000)")
        .alias(f"{c}_percentiles")
        for c in distribution_features
    ],
    *[
        F.max(c).alias(f"{c}_max")
        for c in distribution_features
    ]
).show(truncate=False)

# 3. Verify key behavioral consistency rules
print("=== CONSISTENCY CHECKS ===")

customer_features_df.select(
    F.sum(
        F.when(F.col("total_purchases") > F.col("total_events"), 1)
         .otherwise(0)
    ).alias("customers_purchases_gt_events"),

    F.sum(
        F.when(F.col("total_carts") > F.col("total_events"), 1)
         .otherwise(0)
    ).alias("customers_carts_gt_events"),

    F.sum(
        F.when(
            (F.col("cart_to_view_ratio") < 0) |
            (F.col("purchase_to_view_ratio") < 0) |
            (F.col("sessions_with_cart_ratio") < 0) |
            (F.col("sessions_with_purchase_ratio") < 0),
            1
        ).otherwise(0)
    ).alias("customers_with_negative_ratios"),

    F.countDistinct("user_id").alias("distinct_customer_ids")
).show(truncate=False)

# COMMAND ----------

## prepare features for clustering
from pyspark.sql import functions as F

# Behavioral features selected for the first clustering experiment.
CLUSTER_INPUT_FEATURES = [
    "total_sessions",
    "total_events",
    "total_views",
    "total_carts",
    "total_purchases",
    "distinct_products",
    "distinct_categories",
    "distinct_brands",
    "active_days",
    "avg_session_duration_seconds",
    "cart_to_view_ratio",
    "purchase_to_view_ratio",
    "sessions_with_cart_ratio",
    "sessions_with_purchase_ratio",
    "events_per_session"
]

# Keep customer ID for joining cluster labels later, but never use it as a feature.
cluster_base_df = customer_features_df.select(
    "user_id",
    *CLUSTER_INPUT_FEATURES
)

# Apply log1p to nonnegative, highly skewed count/duration features.
LOG_FEATURES = [
    "total_sessions",
    "total_events",
    "total_views",
    "total_carts",
    "total_purchases",
    "distinct_products",
    "distinct_categories",
    "distinct_brands",
    "active_days",
    "avg_session_duration_seconds",
    "events_per_session"
]

cluster_transformed_df = cluster_base_df

for feature in LOG_FEATURES:
    cluster_transformed_df = cluster_transformed_df.withColumn(
        feature,
        F.log1p(F.col(feature))
    )

print("Rows:", cluster_transformed_df.count())
print("Feature count:", len(CLUSTER_INPUT_FEATURES))

cluster_transformed_df.select(
    "user_id",
    *CLUSTER_INPUT_FEATURES
).show(10, truncate=False)

cluster_transformed_df.select(
    *[
        F.min(feature).alias(f"{feature}_min")
        for feature in CLUSTER_INPUT_FEATURES
    ],
    *[
        F.max(feature).alias(f"{feature}_max")
        for feature in CLUSTER_INPUT_FEATURES
    ]
).show(truncate=False)

# COMMAND ----------

## standardize featueres and create an evaluation sample
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler

# Assemble the 15 behavioral features into a vector.
assembler = VectorAssembler(
    inputCols=CLUSTER_INPUT_FEATURES,
    outputCol="unscaled_features",
    handleInvalid="error"
)

assembled_df = assembler.transform(cluster_transformed_df)

# Standardize each feature using mean and standard deviation.
scaler = StandardScaler(
    inputCol="unscaled_features",
    outputCol="features",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(assembled_df)
scaled_df = scaler_model.transform(assembled_df).select(
    "user_id",
    "features"
)

print("=== STANDARDIZED CUSTOMER DATA ===")
print("Customer count:", scaled_df.count())

scaled_df.select("features").show(5, truncate=False)

# Deterministic sample for selecting a candidate cluster count.
# The same user IDs will be selected on repeated runs.
evaluation_sample = (
    scaled_df
    .withColumn(
        "_sample_key",
        F.pmod(F.xxhash64("user_id"), F.lit(1000000))
    )
    .filter(F.col("_sample_key") < 33000)
    .drop("_sample_key")
)

print("=== EVALUATION SAMPLE ===")
print("Sample size:", evaluation_sample.count())
evaluation_sample.show(5, truncate=False)

# COMMAND ----------

## evaluate candidate cluster counts
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

# Candidate cluster counts
K_VALUES = [3, 4, 5, 6]

# Use Spark's squared Euclidean distance silhouette evaluator.
evaluator = ClusteringEvaluator(
    featuresCol="features",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

evaluation_results = []

for k in K_VALUES:
    print(f"Training K-Means with k={k}...")

    kmeans = KMeans(
        k=k,
        seed=42,
        featuresCol="features",
        predictionCol="prediction",
        maxIter=20,
        tol=0.01,
        initMode="k-means||",
        initSteps=2
    )

    model = kmeans.fit(evaluation_sample)
    predictions = model.transform(evaluation_sample)

    silhouette = evaluator.evaluate(predictions)
    cost = model.summary.trainingCost

    evaluation_results.append(
        (k, float(cost), float(silhouette))
    )

    print(
        f"k={k} | "
        f"training_cost={cost:.2f} | "
        f"silhouette={silhouette:.5f}"
    )

print("\n=== CLUSTER COUNT COMPARISON ===")

results_df = spark.createDataFrame(
    evaluation_results,
    ["k", "training_cost", "silhouette"]
)

results_df.orderBy("k").show(truncate=False)

# COMMAND ----------

## inspect the 5 customer segments
from pyspark.ml.clustering import KMeans
from pyspark.sql import functions as F

FINAL_K = 5

kmeans_5 = KMeans(
    k=FINAL_K,
    seed=42,
    featuresCol="features",
    predictionCol="cluster",
    maxIter=30,
    tol=0.01,
    initMode="k-means||",
    initSteps=2
)

kmeans_5_model = kmeans_5.fit(evaluation_sample)

sample_clustered_df = kmeans_5_model.transform(
    evaluation_sample
)

print("=== SAMPLE CLUSTER SIZES ===")

sample_cluster_sizes = (
    sample_clustered_df
    .groupBy("cluster")
    .agg(
        F.count("*").alias("customers")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("customers") /
            F.lit(evaluation_sample.count()) * 100,
            2
        )
    )
    .orderBy("cluster")
)

sample_cluster_sizes.show(truncate=False)

# COMMAND ----------

## build cluster behavioral profiles
from pyspark.sql import functions as F

# Join cluster assignments to original, interpretable features.
cluster_profile_df = (
    sample_clustered_df
    .select("user_id", "cluster")
    .join(
        customer_features_df,
        on="user_id",
        how="inner"
    )
)

# Summarize customer behavior within each cluster.
cluster_profiles = (
    cluster_profile_df
    .groupBy("cluster")
    .agg(
        F.count("*").alias("customers"),

        F.round(F.avg("total_sessions"), 2).alias("avg_sessions"),
        F.round(F.avg("total_events"), 2).alias("avg_events"),
        F.round(F.avg("total_views"), 2).alias("avg_views"),
        F.round(F.avg("total_carts"), 3).alias("avg_carts"),
        F.round(F.avg("total_purchases"), 3).alias("avg_purchases"),

        F.round(F.avg("distinct_products"), 2).alias("avg_distinct_products"),
        F.round(F.avg("active_days"), 2).alias("avg_active_days"),

        F.round(
            F.avg("cart_to_view_ratio"), 4
        ).alias("avg_cart_to_view_ratio"),

        F.round(
            F.avg("purchase_to_view_ratio"), 4
        ).alias("avg_purchase_to_view_ratio"),

        F.round(
            F.avg("sessions_with_purchase_ratio"), 4
        ).alias("avg_purchase_session_ratio"),

        F.round(
            F.avg("avg_session_duration_seconds"), 2
        ).alias("avg_session_duration_seconds")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("customers") /
            F.lit(sample_cluster_sizes.agg(F.sum("customers")).first()[0])
            * 100,
            2
        )
    )
    .orderBy("cluster")
)

print("=== CUSTOMER SEGMENT BEHAVIORAL PROFILES ===")
cluster_profiles.show(truncate=False)

# COMMAND ----------

## fit the 5 cluster model on all customers
from pyspark.ml.clustering import KMeans
from pyspark.sql import functions as F

FINAL_K = 5

# Fit K-Means on all standardized customer features.
final_kmeans = KMeans(
    k=FINAL_K,
    seed=42,
    featuresCol="features",
    predictionCol="cluster",
    maxIter=30,
    tol=0.01,
    initMode="k-means||",
    initSteps=2
)

print("Fitting final K-Means model on all customers...")

final_kmeans_model = final_kmeans.fit(scaled_df)

print("Full-data model training complete.")

# Assign every customer to a cluster.
customer_cluster_assignments = (
    final_kmeans_model
    .transform(scaled_df)
    .select("user_id", "cluster")
)

print("=== FULL-DATA CLUSTER DISTRIBUTION ===")

full_cluster_sizes = (
    customer_cluster_assignments
    .groupBy("cluster")
    .agg(
        F.count("*").alias("customers")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("customers") /
            F.lit(customer_features_df.count()) * 100,
            2
        )
    )
    .orderBy("cluster")
)

full_cluster_sizes.show(truncate=False)

# COMMAND ----------

## profile the full data clusters
from pyspark.sql import functions as F

# Join final cluster labels to the original customer-level features.
full_cluster_profile_df = (
    customer_cluster_assignments
    .join(
        customer_features_df,
        on="user_id",
        how="inner"
    )
)

# Profile the five clusters using original, untransformed features.
full_cluster_profiles = (
    full_cluster_profile_df
    .groupBy("cluster")
    .agg(
        F.count("*").alias("customers"),

        F.round(F.avg("total_sessions"), 2).alias("avg_sessions"),
        F.round(F.avg("total_events"), 2).alias("avg_events"),
        F.round(F.avg("total_views"), 2).alias("avg_views"),
        F.round(F.avg("total_carts"), 3).alias("avg_carts"),
        F.round(F.avg("total_purchases"), 3).alias("avg_purchases"),

        F.round(
            F.avg("distinct_products"), 2
        ).alias("avg_distinct_products"),

        F.round(F.avg("active_days"), 2).alias("avg_active_days"),

        F.round(
            F.avg("cart_to_view_ratio"), 4
        ).alias("avg_cart_to_view_ratio"),

        F.round(
            F.avg("purchase_to_view_ratio"), 4
        ).alias("avg_purchase_to_view_ratio"),

        F.round(
            F.avg("sessions_with_cart_ratio"), 4
        ).alias("avg_cart_session_ratio"),

        F.round(
            F.avg("sessions_with_purchase_ratio"), 4
        ).alias("avg_purchase_session_ratio"),

        F.round(
            F.avg("avg_session_duration_seconds"), 2
        ).alias("avg_session_duration_seconds")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("customers") / F.lit(3022290) * 100,
            2
        )
    )
    .orderBy("cluster")
)

print("=== FULL-DATA CUSTOMER BEHAVIORAL PROFILES ===")
full_cluster_profiles.show(truncate=False)

print("=== ASSIGNMENT RECONCILIATION ===")
print("Feature table customers:", customer_features_df.count())
print("Assigned customers:", customer_cluster_assignments.count())
print("Distinct assigned users:", customer_cluster_assignments.select("user_id").distinct().count())

# COMMAND ----------

##writes Delta tables in your existing Unity Catalog schema

from pyspark.sql import functions as F

GOLD_FEATURES_TABLE = (
    "ecommerce_intelligence.gold.customer_behavior_features"
)

GOLD_ASSIGNMENTS_TABLE = (
    "ecommerce_intelligence.gold.customer_segment_assignments"
)

GOLD_PROFILES_TABLE = (
    "ecommerce_intelligence.gold.customer_segment_profiles"
)

# 1. Persist customer behavioral features.
(
    customer_features_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOLD_FEATURES_TABLE)
)

print("Saved:", GOLD_FEATURES_TABLE)

# 2. Persist the final customer-to-cluster assignments.
(
    customer_cluster_assignments
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOLD_ASSIGNMENTS_TABLE)
)

print("Saved:", GOLD_ASSIGNMENTS_TABLE)

# 3. Persist aggregate profiles for the full-data model.
(
    full_cluster_profiles
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOLD_PROFILES_TABLE)
)

print("Saved:", GOLD_PROFILES_TABLE)

# 4. Verify row counts after writing.
print("=== GOLD TABLE VERIFICATION ===")

for table_name in [
    GOLD_FEATURES_TABLE,
    GOLD_ASSIGNMENTS_TABLE,
    GOLD_PROFILES_TABLE
]:
    print(table_name, "->", spark.table(table_name).count(), "rows")

# COMMAND ----------

# ## save the fitted model with mlflow
# import mlflow
# import mlflow.spark

# # Reuse the existing MLflow experiment for this project.
# mlflow.set_experiment("/Shared/ecommerce-customer-intelligence-m8")

# with mlflow.start_run(run_name="customer_behavioral_segmentation_k5") as run:

#     mlflow.log_params({
#         "algorithm": "KMeans",
#         "k": 5,
#         "seed": 42,
#         "max_iter": 30,
#         "tolerance": 0.01,
#         "init_mode": "k-means||",
#         "init_steps": 2,
#         "feature_count": len(CLUSTER_INPUT_FEATURES),
#         "evaluation_sample_size": 99233,
#         "sample_silhouette_k5": 0.4995647352155635
#     })

#     mlflow.log_dict(
#         {
#             "features": CLUSTER_INPUT_FEATURES,
#             "log_transformed_features": LOG_FEATURES,
#             "scaler": {
#                 "with_mean": True,
#                 "with_std": True
#             },
#             "cluster_ids": [0, 1, 2, 3, 4],
#             "training_population": 3022290,
#             "evaluation_note": (
#                 "Silhouette was measured on the evaluation sample "
#                 "using the sample-fitted model, not the full-data model."
#             )
#         },
#         "segmentation_metadata.json"
#     )

#     mlflow.spark.log_model(
#         spark_model=scaler_model,
#         artifact_path="standard_scaler"
#     )

#     mlflow.spark.log_model(
#         spark_model=final_kmeans_model,
#         artifact_path="kmeans_model"
#     )

#     print("MLflow run ID:", run.info.run_id)
#     print("MLflow run status:", run.info.status)

# COMMAND ----------

## solving the error above:--> This is the same Databricks serverless storage restriction we handled successfully in M7. Your MLflow run was created and the parameters were logged, but the Spark model artifacts could not be saved because MLFLOW_DFS_TMP is not configured for this notebook session.

## step 13.A: Configure the unity catalog volume
import os

MLFLOW_TMP_DIR = "/Volumes/ecommerce_intelligence/bronze/raw_data/mlflow_tmp"

# Configure temporary storage for Spark ML model artifacts.
os.environ["MLFLOW_DFS_TMP"] = MLFLOW_TMP_DIR

# Verify the configuration.
print("MLFLOW_DFS_TMP:", os.environ.get("MLFLOW_DFS_TMP"))

# COMMAND ----------

## retry model logging
import mlflow
import mlflow.spark

mlflow.set_experiment("/Shared/ecommerce-customer-intelligence-m8")

with mlflow.start_run(
    run_name="customer_behavioral_segmentation_k5_artifacts"
) as run:

    mlflow.log_params({
        "algorithm": "KMeans",
        "k": 5,
        "seed": 42,
        "max_iter": 30,
        "tolerance": 0.01,
        "init_mode": "k-means||",
        "init_steps": 2,
        "feature_count": len(CLUSTER_INPUT_FEATURES),
        "evaluation_sample_size": 99233,
        "sample_silhouette_k5": 0.4995647352155635
    })

    mlflow.log_dict(
        {
            "features": CLUSTER_INPUT_FEATURES,
            "log_transformed_features": LOG_FEATURES,
            "scaler": {
                "with_mean": True,
                "with_std": True
            },
            "cluster_ids": [0, 1, 2, 3, 4],
            "training_population": 3022290,
            "evaluation_note": (
                "Silhouette was measured on the sample-fitted model; "
                "it is not the silhouette score of the full-data model."
            )
        },
        "segmentation_metadata.json"
    )

    mlflow.spark.log_model(
        spark_model=scaler_model,
        artifact_path="standard_scaler",
        dfs_tmpdir=MLFLOW_TMP_DIR
    )

    mlflow.spark.log_model(
        spark_model=final_kmeans_model,
        artifact_path="kmeans_model",
        dfs_tmpdir=MLFLOW_TMP_DIR
    )

    print("MLflow run ID:", run.info.run_id)
    print("MLflow run status:", run.info.status)

# COMMAND ----------

## Load and smoke test the saved models

import mlflow
import mlflow.spark
from pyspark.sql import functions as F

RUN_ID = "6057fbc453474f58b6ed7b062fbe1997"

# Configure the MLflow temporary directory if not already set.
MLFLOW_TMP_DIR = "/Volumes/ecommerce_intelligence/bronze/raw_data/mlflow_tmp"

# Load the saved models first.
RUN_URI = f"runs:/{RUN_ID}"

loaded_scaler = mlflow.spark.load_model(
    f"{RUN_URI}/standard_scaler",
    dfs_tmpdir=MLFLOW_TMP_DIR
)

loaded_kmeans = mlflow.spark.load_model(
    f"{RUN_URI}/kmeans_model",
    dfs_tmpdir=MLFLOW_TMP_DIR
)

print("Both saved Spark ML models loaded successfully.")

# Rebuild a small test set using the same feature transformations.
smoke_test_base = customer_features_df.select(
    "user_id",
    *CLUSTER_INPUT_FEATURES
)

smoke_test_transformed = smoke_test_base

for feature in LOG_FEATURES:
    smoke_test_transformed = smoke_test_transformed.withColumn(
        feature,
        F.log1p(F.col(feature))
    )

# Apply the assembler and saved scaler.
smoke_test_assembled = assembler.transform(
    smoke_test_transformed
)

smoke_test_scaled = loaded_scaler.transform(
    smoke_test_assembled
)

# Generate predictions; the output column is "cluster".
smoke_test_predictions = (
    loaded_kmeans.transform(smoke_test_scaled)
    .select("user_id", "cluster")
    .limit(10)
)

print("=== SAVED MODEL PREDICTION SMOKE TEST ===")
smoke_test_predictions.show(truncate=False)

# Check the MLflow run status.
client = mlflow.tracking.MlflowClient()
run_info = client.get_run(RUN_ID)

print("MLflow run status:", run_info.info.status)


# COMMAND ----------

## verified persisted table and cluster assignment

from pyspark.sql import functions as F

# Verify all three persisted Gold tables.
features_table = "ecommerce_intelligence.gold.customer_behavior_features"
assignments_table = "ecommerce_intelligence.gold.customer_segment_assignments"
profiles_table = "ecommerce_intelligence.gold.customer_segment_profiles"

features_df = spark.table(features_table)
assignments_df = spark.table(assignments_table)
profiles_df = spark.table(profiles_table)

print("=== M8 GOLD TABLE VERIFICATION ===")
print("Customer behavior features:", features_df.count())
print("Customer segment assignments:", assignments_df.count())
print("Customer segment profiles:", profiles_df.count())

print("\n=== CLUSTER POPULATION ===")
(
    assignments_df
    .groupBy("cluster")
    .agg(
        F.count("*").alias("customers"),
        F.countDistinct("user_id").alias("distinct_customers")
    )
    .orderBy("cluster")
    .show(truncate=False)
)

print("\n=== SEGMENT PROFILES ===")
profiles_df.orderBy("cluster").show(truncate=False)

# Verify assignment uniqueness and missing cluster labels.
print(
    "Duplicate customer assignments:",
    assignments_df.count() - assignments_df.select("user_id").distinct().count()
)

print(
    "Missing cluster assignments:",
    assignments_df.filter(F.col("cluster").isNull()).count()
)


# COMMAND ----------



# COMMAND ----------

