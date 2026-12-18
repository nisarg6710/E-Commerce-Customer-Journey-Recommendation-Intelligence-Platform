# Databricks notebook source
## inspect available inputs

from pyspark.sql import functions as F

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

SESSION_GOLD_TABLE = (
    "ecommerce_intelligence.gold.customer_sessions"
)

FUNNEL_GOLD_TABLE = (
    "ecommerce_intelligence.gold.customer_journey_funnel"
)

events_df = spark.table(SESSIONIZED_TABLE)
sessions_df = spark.table(SESSION_GOLD_TABLE)
funnel_df = spark.table(FUNNEL_GOLD_TABLE)

print("=== M6: CUSTOMER BEHAVIORAL FEATURES ===")

print("\nSessionized event columns:")
print(events_df.columns)

print("\nSession-level Gold columns:")
print(sessions_df.columns)

print("\nSession-level rows:", sessions_df.count())
print("Funnel metric rows:", funnel_df.count())

print("\nSession event-count distribution:")
sessions_df.select(
    "event_count"
).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()

print("\nPurchase label distribution (session-level):")
sessions_df.groupBy(
    "has_purchase"
).count().orderBy(
    "has_purchase"
).show()


# COMMAND ----------

## step-3: define a leakage-safe prediction cohort

from pyspark.sql import functions as F
from pyspark.sql.window import Window

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

events_df = spark.table(SESSIONIZED_TABLE)

event_order = [
    F.col("event_time").asc(),
    F.col("event_type").asc(),
    F.col("product_id").asc(),
    F.col("category_id").asc(),
    F.col("price").asc(),
    F.col("user_session").asc_nulls_first()
]

session_event_window = (
    Window
    .partitionBy("derived_session_id")
    .orderBy(*event_order)
)

ordered_events_df = events_df.withColumn(
    "event_number",
    F.row_number().over(session_event_window)
)

# Aggregate features from the first three events and
# outcomes occurring before or after the prediction point.
session_cohort_df = (
    ordered_events_df
    .groupBy("derived_session_id", "user_id")
    .agg(
        F.count("*").alias("total_event_count"),

        F.sum(
            F.when(F.col("event_number") <= 3, 1).otherwise(0)
        ).alias("first3_event_count"),

        F.sum(
            F.when(
                (F.col("event_number") <= 3)
                & (F.col("event_type") == "purchase"),
                1
            ).otherwise(0)
        ).alias("purchases_first3"),

        F.sum(
            F.when(
                (F.col("event_number") > 3)
                & (F.col("event_type") == "purchase"),
                1
            ).otherwise(0)
        ).alias("purchases_after_first3"),

        F.sum(
            F.when(
                (F.col("event_number") <= 3)
                & (F.col("event_type") == "view"),
                1
            ).otherwise(0)
        ).alias("views_first3"),

        F.sum(
            F.when(
                (F.col("event_number") <= 3)
                & (F.col("event_type") == "cart"),
                1
            ).otherwise(0)
        ).alias("carts_first3"),

        F.countDistinct(
            F.when(F.col("event_number") <= 3, F.col("product_id"))
        ).alias("unique_products_first3"),

        F.countDistinct(
            F.when(F.col("event_number") <= 3, F.col("category_id"))
        ).alias("unique_categories_first3"),

        F.avg(
            F.when(F.col("event_number") <= 3, F.col("price"))
        ).alias("avg_price_first3"),

        F.min(
            F.when(F.col("event_number") <= 3, F.col("event_time"))
        ).alias("first_event_time"),

        F.max(
            F.when(F.col("event_number") <= 3, F.col("event_time"))
        ).alias("third_event_time")
    )
    .withColumn(
        "elapsed_seconds_first3",
        F.col("third_event_time").cast("long")
        - F.col("first_event_time").cast("long")
    )
    .withColumn(
        "will_purchase_later",
        F.when(F.col("purchases_after_first3") > 0, 1).otherwise(0)
    )
)

eligible_cohort_df = session_cohort_df.filter(
    (F.col("first3_event_count") == 3)
    & (F.col("purchases_first3") == 0)
)

print("=== M6: PREDICTION COHORT VALIDATION ===")

session_cohort_df.agg(
    F.count("*").alias("all_sessions"),
    F.sum(
        F.when(F.col("total_event_count") < 3, 1).otherwise(0)
    ).alias("sessions_under_3_events"),
    F.sum(
        F.when(F.col("purchases_first3") > 0, 1).otherwise(0)
    ).alias("sessions_with_purchase_in_first3")
).show(truncate=False)

print("\nEligible cohort:")
eligible_cohort_df.agg(
    F.count("*").alias("eligible_sessions"),
    F.sum("will_purchase_later").alias("positive_labels"),
    F.sum(
        F.when(F.col("will_purchase_later") == 0, 1).otherwise(0)
    ).alias("negative_labels"),
    F.avg("will_purchase_later").alias("purchase_later_rate")
).show(truncate=False)

print("\nLabel distribution:")
eligible_cohort_df.groupBy(
    "will_purchase_later"
).count().orderBy(
    "will_purchase_later"
).show()


# COMMAND ----------

## step-4: save the initial feature dataset

FEATURE_TABLE = (
    "ecommerce_intelligence.gold.purchase_intent_features"
)

(
    eligible_cohort_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(FEATURE_TABLE)
)

print("Saved feature table:", FEATURE_TABLE)
print("Expected rows:", 3952405)


# COMMAND ----------

## step-5: verify the persisted dataset

features_check = spark.table(
    "ecommerce_intelligence.gold.purchase_intent_features"
)

print("=== FEATURE TABLE VERIFICATION ===")
print("Rows:", features_check.count())

print("\nSchema:")
features_check.printSchema()

print("\nLabel distribution:")
features_check.groupBy(
    "will_purchase_later"
).count().orderBy(
    "will_purchase_later"
).show()

print("\nFeature null checks:")
features_check.select(
    F.sum(F.col("views_first3").isNull().cast("long"))
        .alias("null_views_first3"),
    F.sum(F.col("carts_first3").isNull().cast("long"))
        .alias("null_carts_first3"),
    F.sum(F.col("unique_products_first3").isNull().cast("long"))
        .alias("null_unique_products_first3"),
    F.sum(F.col("unique_categories_first3").isNull().cast("long"))
        .alias("null_unique_categories_first3"),
    F.sum(F.col("avg_price_first3").isNull().cast("long"))
        .alias("null_avg_price_first3"),
    F.sum(F.col("elapsed_seconds_first3").isNull().cast("long"))
        .alias("null_elapsed_seconds_first3")
).show()


# COMMAND ----------

##step-6: Define the final modelling feature

from pyspark.sql import functions as F

FEATURE_TABLE = (
    "ecommerce_intelligence.gold.purchase_intent_features"
)

features_df = spark.table(FEATURE_TABLE)

# Features observable by the end of event 3.
MODEL_FEATURES = [
    "views_first3",
    "carts_first3",
    "unique_products_first3",
    "unique_categories_first3",
    "avg_price_first3",
    "elapsed_seconds_first3"
]

LABEL_COLUMN = "will_purchase_later"

model_df = features_df.select(
    *MODEL_FEATURES,
    LABEL_COLUMN
)

print("=== MODEL FEATURE VALIDATION ===")
print("Feature columns:", MODEL_FEATURES)
print("Label column:", LABEL_COLUMN)
print("Rows:", model_df.count())

print("\nFeature summary:")
model_df.select(*MODEL_FEATURES).summary(
    "count", "mean", "stddev", "min", "50%", "90%", "max"
).show(truncate=False)

print("\nLabel counts:")
model_df.groupBy(LABEL_COLUMN).count().show()

print("\nMissing values:")
model_df.select([
    F.sum(F.col(c).isNull().cast("long")).alias(c)
    for c in MODEL_FEATURES + [LABEL_COLUMN]
]).show()


# COMMAND ----------

##step-7: prepare a leakage aware train-test-split

from pyspark.sql import functions as F

FEATURE_TABLE = (
    "ecommerce_intelligence.gold.purchase_intent_features"
)

features_df = spark.table(FEATURE_TABLE)

MODEL_FEATURES = [
    "views_first3",
    "carts_first3",
    "unique_products_first3",
    "unique_categories_first3",
    "avg_price_first3",
    "elapsed_seconds_first3"
]

LABEL_COLUMN = "will_purchase_later"

# Keep identifiers only for splitting and validation.
# They are not model features.
split_df = features_df.select(
    "user_id",
    *MODEL_FEATURES,
    LABEL_COLUMN
)

# Assign every user to exactly one split.
user_splits = (
    split_df
    .select("user_id")
    .distinct()
    .withColumn(
        "split_bucket",
        F.pmod(F.xxhash64("user_id"), F.lit(100))
    )
    .withColumn(
        "dataset_split",
        F.when(F.col("split_bucket") < 70, "train")
         .when(F.col("split_bucket") < 85, "validation")
         .otherwise("test")
    )
    .select("user_id", "dataset_split")
)

split_data = split_df.join(
    user_splits,
    on="user_id",
    how="inner"
)

print("=== USER-LEVEL SPLIT SUMMARY ===")

split_data.groupBy("dataset_split").agg(
    F.count("*").alias("sessions"),
    F.countDistinct("user_id").alias("users"),
    F.sum(LABEL_COLUMN).alias("positive_sessions"),
    F.avg(LABEL_COLUMN).alias("positive_rate")
).orderBy("dataset_split").show(truncate=False)

print("\nFeature and label null checks:")
split_data.select([
    F.sum(F.col(c).isNull().cast("long")).alias(c)
    for c in MODEL_FEATURES + [LABEL_COLUMN, "user_id"]
]).show()

print("\nCheck for users assigned to multiple splits:")
user_splits.groupBy("user_id").agg(
    F.countDistinct("dataset_split").alias("split_count")
).filter(
    F.col("split_count") > 1
).show()


# COMMAND ----------

## step-8: Train a logistic regression baseline

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

MODEL_FEATURES = [
    "views_first3",
    "carts_first3",
    "unique_products_first3",
    "unique_categories_first3",
    "avg_price_first3",
    "elapsed_seconds_first3"
]

LABEL_COLUMN = "will_purchase_later"

train_df = split_data.filter(
    F.col("dataset_split") == "train"
)

validation_df = split_data.filter(
    F.col("dataset_split") == "validation"
)

print("Training rows:", train_df.count())
print("Validation rows:", validation_df.count())

assembler = VectorAssembler(
    inputCols=MODEL_FEATURES,
    outputCol="raw_features",
    handleInvalid="error"
)

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="scaled_features",
    withMean=False,
    withStd=True
)

lr = LogisticRegression(
    featuresCol="scaled_features",
    labelCol=LABEL_COLUMN,
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.0
)

pipeline = Pipeline(stages=[assembler, scaler, lr])

print("\nTraining Logistic Regression...")
lr_model = pipeline.fit(train_df)

print("Training completed.")

validation_predictions = lr_model.transform(validation_df)

roc_evaluator = BinaryClassificationEvaluator(
    labelCol=LABEL_COLUMN,
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol=LABEL_COLUMN,
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

roc_auc = roc_evaluator.evaluate(validation_predictions)
pr_auc = pr_evaluator.evaluate(validation_predictions)

print("\n=== VALIDATION RESULTS ===")
print("ROC-AUC:", roc_auc)
print("PR-AUC:", pr_auc)

# Initial metrics using Spark's default probability threshold of 0.5.
confusion = validation_predictions.agg(
    F.sum(
        F.when(
            (F.col("prediction") == 1.0)
            & (F.col(LABEL_COLUMN) == 1),
            1
        ).otherwise(0)
    ).alias("true_positive"),
    F.sum(
        F.when(
            (F.col("prediction") == 0.0)
            & (F.col(LABEL_COLUMN) == 0),
            1
        ).otherwise(0)
    ).alias("true_negative"),
    F.sum(
        F.when(
            (F.col("prediction") == 1.0)
            & (F.col(LABEL_COLUMN) == 0),
            1
        ).otherwise(0)
    ).alias("false_positive"),
    F.sum(
        F.when(
            (F.col("prediction") == 0.0)
            & (F.col(LABEL_COLUMN) == 1),
            1
        ).otherwise(0)
    ).alias("false_negative")
).first()

tp = confusion["true_positive"]
tn = confusion["true_negative"]
fp = confusion["false_positive"]
fn = confusion["false_negative"]

precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)

print("\n=== THRESHOLD 0.5 ===")
print("True positives:", tp)
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)


# COMMAND ----------

## step-9: tune the decision threshold:

from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

# No .cache() or .persist() on Serverless.
scored_validation = validation_predictions.select(
    F.col(LABEL_COLUMN).cast("int").alias("label"),
    vector_to_array("probability")[1].alias("purchase_probability")
)

thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

# Calculate confusion-matrix counts for all thresholds in one Spark action.
expressions = []

for threshold in thresholds:
    tag = str(int(threshold * 100)).zfill(2)
    predicted_positive = F.col("purchase_probability") >= threshold

    expressions.extend([
        F.sum(
            F.when(
                predicted_positive & (F.col("label") == 1), 1
            ).otherwise(0)
        ).alias(f"tp_{tag}"),

        F.sum(
            F.when(
                predicted_positive & (F.col("label") == 0), 1
            ).otherwise(0)
        ).alias(f"fp_{tag}"),

        F.sum(
            F.when(
                (~predicted_positive) & (F.col("label") == 1), 1
            ).otherwise(0)
        ).alias(f"fn_{tag}")
    ])

counts = scored_validation.agg(*expressions).first()

results = []

for threshold in thresholds:
    tag = str(int(threshold * 100)).zfill(2)

    tp = int(counts[f"tp_{tag}"] or 0)
    fp = int(counts[f"fp_{tag}"] or 0)
    fn = int(counts[f"fn_{tag}"] or 0)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    results.append((
        threshold, tp, fp, fn, precision, recall, f1
    ))

threshold_results = spark.createDataFrame(
    results,
    [
        "threshold",
        "true_positive",
        "false_positive",
        "false_negative",
        "precision",
        "recall",
        "f1"
    ]
)

print("=== VALIDATION THRESHOLD COMPARISON ===")

threshold_results.select(
    "threshold",
    "true_positive",
    "false_positive",
    "false_negative",
    F.round("precision", 4).alias("precision"),
    F.round("recall", 4).alias("recall"),
    F.round("f1", 4).alias("f1")
).orderBy("threshold").show(truncate=False)


# COMMAND ----------

## step-10: record the selected threshold
# Provisional threshold selected using validation results
SELECTED_THRESHOLD = 0.20

print("Selected model: Logistic Regression")
print(f"Selected threshold: {SELECTED_THRESHOLD}")
print("Selection basis: Best observed validation F1-score")

# COMMAND ----------

## step-11: Train random forest
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

FEATURE_COLUMNS = [
    "views_first3",
    "carts_first3",
    "unique_products_first3",
    "unique_categories_first3",
    "avg_price_first3",
    "elapsed_seconds_first3"
]

LABEL_COLUMN = "will_purchase_later"

# Assemble the same features used by Logistic Regression
assembler = VectorAssembler(
    inputCols=FEATURE_COLUMNS,
    outputCol="features",
    handleInvalid="error"
)

# Initial Random Forest baseline
rf = RandomForestClassifier(
    labelCol=LABEL_COLUMN,
    featuresCol="features",
    numTrees=50,
    maxDepth=8,
    seed=42
)

rf_pipeline = Pipeline(stages=[assembler, rf])

# Train only on the training split
rf_model = rf_pipeline.fit(train_df)

# Evaluate on validation data only
rf_validation_predictions = rf_model.transform(validation_df)

roc_evaluator = BinaryClassificationEvaluator(
    labelCol=LABEL_COLUMN,
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol=LABEL_COLUMN,
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

rf_roc_auc = roc_evaluator.evaluate(rf_validation_predictions)
rf_pr_auc = pr_evaluator.evaluate(rf_validation_predictions)

print("=== RANDOM FOREST — VALIDATION RESULTS ===")
print(f"ROC-AUC: {rf_roc_auc:.4f}")
print(f"PR-AUC:  {rf_pr_auc:.4f}")

# COMMAND ----------

## evaluate random forest at different thresholds:
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

# Extract the actual labels and predicted purchase probabilities
rf_scored_validation = rf_validation_predictions.select(
    F.col(LABEL_COLUMN).cast("int").alias("label"),
    vector_to_array("probability")[1].alias("purchase_probability")
)

thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

# Calculate confusion-matrix counts for all thresholds in one aggregation
metrics = []

for threshold in thresholds:
    tp = F.sum(
        F.when(
            (F.col("purchase_probability") >= threshold) &
            (F.col("label") == 1), 1
        ).otherwise(0)
    ).alias(f"tp_{threshold}")

    fp = F.sum(
        F.when(
            (F.col("purchase_probability") >= threshold) &
            (F.col("label") == 0), 1
        ).otherwise(0)
    ).alias(f"fp_{threshold}")

    fn = F.sum(
        F.when(
            (F.col("purchase_probability") < threshold) &
            (F.col("label") == 1), 1
        ).otherwise(0)
    ).alias(f"fn_{threshold}")

    metrics.extend([tp, fp, fn])

counts = rf_scored_validation.agg(*metrics).first()

print("=== RANDOM FOREST: VALIDATION THRESHOLD COMPARISON ===")
print(
    f"{'Threshold':<12}{'Precision':<12}"
    f"{'Recall':<12}{'F1':<12}"
)

for threshold in thresholds:
    tp = counts[f"tp_{threshold}"] or 0
    fp = counts[f"fp_{threshold}"] or 0
    fn = counts[f"fn_{threshold}"] or 0

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    print(
        f"{threshold:<12.2f}{precision:<12.4f}"
        f"{recall:<12.4f}{f1:<12.4f}"
    )

# COMMAND ----------

## inspect random forest probabilities
from pyspark.sql import functions as F

print("=== RANDOM FOREST PROBABILITY DISTRIBUTION ===")

rf_scored_validation.agg(
    F.min("purchase_probability").alias("min_probability"),
    F.expr(
        "percentile_approx(purchase_probability, 0.10)"
    ).alias("p10"),
    F.expr(
        "percentile_approx(purchase_probability, 0.25)"
    ).alias("p25"),
    F.expr(
        "percentile_approx(purchase_probability, 0.50)"
    ).alias("median"),
    F.expr(
        "percentile_approx(purchase_probability, 0.75)"
    ).alias("p75"),
    F.expr(
        "percentile_approx(purchase_probability, 0.90)"
    ).alias("p90"),
    F.max("purchase_probability").alias("max_probability"),
    F.countDistinct("purchase_probability").alias(
        "distinct_probability_values"
    )
).show(truncate=False)

print("=== MOST COMMON PREDICTED PROBABILITIES ===")

rf_scored_validation.groupBy(
    "purchase_probability"
).count().orderBy(
    F.desc("count")
).show(10, truncate=False)

# COMMAND ----------

## recreate the train-test-validation split
from pyspark.sql import functions as F

# Reload the persisted Gold feature table
features_df = spark.table(
    "ecommerce_intelligence.gold.purchase_intent_features"
)

# Reproduce the original deterministic user-level split
split_df = features_df.withColumn(
    "split_bucket",
    F.pmod(
        F.xxhash64("user_id"),
        F.lit(100)
    )
)

train_df = split_df.filter(
    F.col("split_bucket") < 70
).drop("split_bucket")

validation_df = split_df.filter(
    (F.col("split_bucket") >= 70) &
    (F.col("split_bucket") < 85)
).drop("split_bucket")

test_df = split_df.filter(
    F.col("split_bucket") >= 85
).drop("split_bucket")

print("=== RECONSTRUCTED DATA SPLITS ===")

for name, df in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:
    print(f"{name}: {df.count():,} sessions")

print("\nTest split label distribution:")
test_df.groupBy("will_purchase_later").count().orderBy(
    "will_purchase_later"
).show()

# COMMAND ----------

## final test--> evaluating both the models on the test split:-
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# Thresholds selected using validation results only
LR_THRESHOLD = 0.20
RF_THRESHOLD = 0.20

# Generate test predictions using the already-trained models
lr_test_predictions = lr_model.transform(test_df)
rf_test_predictions = rf_model.transform(test_df)

def evaluate_test_model(predictions, model_name, threshold):
    scored = predictions.select(
        F.col(LABEL_COLUMN).cast("int").alias("label"),
        vector_to_array("probability")[1].alias("probability_positive"),
        F.col("rawPrediction").alias("raw_prediction")
    )

    # Compute threshold-dependent classification metrics
    classified = scored.withColumn(
        "prediction",
        (F.col("probability_positive") >= threshold).cast("int")
    )

    counts = classified.agg(
        F.sum(
            F.when(
                (F.col("label") == 1) & (F.col("prediction") == 1), 1
            ).otherwise(0)
        ).alias("tp"),
        F.sum(
            F.when(
                (F.col("label") == 0) & (F.col("prediction") == 1), 1
            ).otherwise(0)
        ).alias("fp"),
        F.sum(
            F.when(
                (F.col("label") == 1) & (F.col("prediction") == 0), 1
            ).otherwise(0)
        ).alias("fn"),
        F.sum(
            F.when(
                (F.col("label") == 0) & (F.col("prediction") == 0), 1
            ).otherwise(0)
        ).alias("tn")
    ).first()

    tp = counts["tp"] or 0
    fp = counts["fp"] or 0
    fn = counts["fn"] or 0
    tn = counts["tn"] or 0

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    roc_auc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="raw_prediction",
        metricName="areaUnderROC"
    ).evaluate(scored)

    pr_auc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="raw_prediction",
        metricName="areaUnderPR"
    ).evaluate(scored)

    return (
        model_name, threshold, roc_auc, pr_auc,
        precision, recall, f1, tp, fp, fn, tn
    )


lr_results = evaluate_test_model(
    lr_test_predictions, "Logistic Regression", LR_THRESHOLD
)

rf_results = evaluate_test_model(
    rf_test_predictions, "Random Forest", RF_THRESHOLD
)

results_df = spark.createDataFrame(
    [lr_results, rf_results],
    [
        "model", "threshold", "roc_auc", "pr_auc",
        "precision", "recall", "f1",
        "true_positive", "false_positive",
        "false_negative", "true_negative"
    ]
)

print("=== FINAL TEST-SET COMPARISON ===")
results_df.show(truncate=False)

# COMMAND ----------

## understand what drives purchase intent
# Extract the trained Random Forest stage from the pipeline
rf_classifier = rf_model.stages[-1]

feature_importances = rf_classifier.featureImportances.toArray()

importance_rows = [
    (feature, float(importance))
    for feature, importance in zip(
        FEATURE_COLUMNS,
        feature_importances
    )
]

importance_df = spark.createDataFrame(
    importance_rows,
    ["feature", "importance"]
).orderBy(F.desc("importance"))

print("=== RANDOM FOREST FEATURE IMPORTANCE ===")
importance_df.show(truncate=False)

# COMMAND ----------

## step-1: check mlflow and the current model
import mlflow
import pyspark

print("=== M6 MODEL LIFECYCLE CHECK ===")

print("MLflow version:", mlflow.__version__)
print("MLflow tracking URI:", mlflow.get_tracking_uri())
print("MLflow registry URI:", mlflow.get_registry_uri())

print("\n=== MODEL AVAILABILITY ===")
print("Random Forest pipeline available:", "rf_model" in globals())
print("Feature list available:", "FEATURE_COLUMNS" in globals())
print("Label column available:", "LABEL_COLUMN" in globals())

if "rf_model" in globals():
    print("Pipeline stages:", [
        type(stage).__name__ for stage in rf_model.stages
    ])

if "FEATURE_COLUMNS" in globals():
    print("Features:", FEATURE_COLUMNS)

print("\n=== SELECTED MODEL CONFIGURATION ===")
print("Model: Random Forest")
print("Trees: 50")
print("Maximum depth: 8")
print("Selected threshold: 0.20")
print("Validation PR-AUC: 0.2550")
print("Test PR-AUC: 0.2481")
print("Test F1-score: 0.3144")

# COMMAND ----------

# ## step-2: create an mlflow run and log the model:
# import mlflow
# import mlflow.spark
# import json

# EXPERIMENT_NAME = "/Shared/ecommerce-customer-intelligence-m6"

# mlflow.set_experiment(EXPERIMENT_NAME)

# with mlflow.start_run(run_name="random_forest_purchase_intent_v1") as run:

#     # 1. Log model configuration and feature metadata
#     mlflow.log_params({
#         "model_type": "RandomForestClassifier",
#         "num_trees": 50,
#         "max_depth": 8,
#         "seed": 42,
#         "selected_threshold": 0.20,
#         "feature_count": len(FEATURE_COLUMNS),
#         "feature_columns": json.dumps(FEATURE_COLUMNS),
#         "label_column": LABEL_COLUMN,
#         "prediction_horizon": "later_in_same_derived_session",
#         "feature_table": (
#             "ecommerce_intelligence.gold.purchase_intent_features"
#         ),
#         "split_strategy": "deterministic_user_level_hash_split"
#     })

#     # 2. Log validation metrics
#     mlflow.log_metrics({
#         "validation_roc_auc": 0.6757,
#         "validation_pr_auc": 0.2550,
#         "validation_precision_at_020": 0.4299,
#         "validation_recall_at_020": 0.2577,
#         "validation_f1_at_020": 0.3223
#     })

#     # 3. Log held-out test metrics
#     mlflow.log_metrics({
#         "test_roc_auc": 0.6745070840066714,
#         "test_pr_auc": 0.24813614010761312,
#         "test_precision_at_020": 0.4209378773648195,
#         "test_recall_at_020": 0.2509348317302885,
#         "test_f1_at_020": 0.31442853384447705,
#         "test_true_positive": 12549,
#         "test_false_positive": 17263,
#         "test_false_negative": 37460,
#         "test_true_negative": 524998
#     })

#     # 4. Add explanatory tags
#     mlflow.set_tags({
#         "project": "ecommerce-customer-intelligence",
#         "milestone": "M6",
#         "model_role": "leading_candidate",
#         "threshold_selection": "validation_f1",
#         "test_set_usage": "final_evaluation_only"
#     })

#     # 5. Log the existing trained Spark ML pipeline
#     mlflow.spark.log_model(
#         spark_model=rf_model,
#         artifact_path="model"
#     )

#     print("=== MLFLOW RUN LOGGED ===")
#     print("Experiment:", EXPERIMENT_NAME)
#     print("Run ID:", run.info.run_id)
#     print("Run status:", run.info.status)

# COMMAND ----------

### Solving the error
##1. Configure a temporary path in your existing Volume

import os

MLFLOW_TMP_DIR = (
    "/Volumes/ecommerce_intelligence/bronze/raw_data/mlflow_tmp"
)

# Make the directory available for temporary model files
dbutils.fs.mkdirs(MLFLOW_TMP_DIR)

# Configure MLflow's Spark model temporary storage
os.environ["MLFLOW_DFS_TMP"] = MLFLOW_TMP_DIR

print("MLflow temporary directory:", MLFLOW_TMP_DIR)
print("Environment variable configured:", 
      os.environ.get("MLFLOW_DFS_TMP"))

# COMMAND ----------

##2. Log the model in new mlflow run
import mlflow
import mlflow.spark
import json

EXPERIMENT_NAME = "/Shared/ecommerce-customer-intelligence-m6"

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(
    run_name="random_forest_purchase_intent_v1_fixed"
) as run:

    mlflow.log_params({
        "model_type": "RandomForestClassifier",
        "num_trees": 50,
        "max_depth": 8,
        "seed": 42,
        "selected_threshold": 0.20,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": json.dumps(FEATURE_COLUMNS),
        "label_column": LABEL_COLUMN,
        "prediction_horizon": "later_in_same_derived_session",
        "feature_table": (
            "ecommerce_intelligence.gold.purchase_intent_features"
        ),
        "split_strategy": "deterministic_user_level_hash_split"
    })

    mlflow.log_metrics({
        "validation_roc_auc": 0.6757,
        "validation_pr_auc": 0.2550,
        "validation_precision_at_020": 0.4299,
        "validation_recall_at_020": 0.2577,
        "validation_f1_at_020": 0.3223,

        "test_roc_auc": 0.6745070840066714,
        "test_pr_auc": 0.24813614010761312,
        "test_precision_at_020": 0.4209378773648195,
        "test_recall_at_020": 0.2509348317302885,
        "test_f1_at_020": 0.31442853384447705,

        "test_true_positive": 12549,
        "test_false_positive": 17263,
        "test_false_negative": 37460,
        "test_true_negative": 524998
    })

    mlflow.set_tags({
        "project": "ecommerce-customer-intelligence",
        "milestone": "M6",
        "model_role": "leading_candidate",
        "threshold_selection": "validation_f1",
        "test_set_usage": "final_evaluation_only"
    })

    mlflow.spark.log_model(
        spark_model=rf_model,
        artifact_path="model",
        dfs_tmpdir=MLFLOW_TMP_DIR
    )

    print("Model artifact logged successfully.")
    print("Run ID:", run.info.run_id)
    print("Run status:", run.info.status)

# COMMAND ----------

##3. Verify the mlflow run and artifact
import mlflow

RUN_ID = "d2f03fab5b884a5e97a2bdf6f3c7b90a"

run = mlflow.get_run(RUN_ID)

print("=== MLFLOW RUN VERIFICATION ===")
print("Run ID:", run.info.run_id)
print("Status:", run.info.status)
print("Experiment ID:", run.info.experiment_id)

print("\n=== LOGGED ARTIFACTS ===")
for artifact in mlflow.artifacts.list_artifacts(
    run_id=RUN_ID,
    artifact_path="model"
):
    print(artifact.path, "| directory:", artifact.is_dir)

# COMMAND ----------

# ## 4.1 register the model in unity catalog
# import numpy as np
# from mlflow.models import ModelSignature
# from mlflow.types import Schema, ColSpec, TensorSpec
# from mlflow.types.schema import DataType

# input_schema = Schema([
#     ColSpec(DataType.double, "views_first3"),
#     ColSpec(DataType.double, "carts_first3"),
#     ColSpec(DataType.double, "unique_products_first3"),
#     ColSpec(DataType.double, "unique_categories_first3"),
#     ColSpec(DataType.double, "avg_price_first3"),
#     ColSpec(DataType.double, "elapsed_seconds_first3")
# ])

# output_schema = Schema([
#     ColSpec(DataType.double, "prediction"),
#     TensorSpec(np.dtype("float64"), (-1, 2), "probability")
# ])

# signature = ModelSignature(
#     inputs=input_schema,
#     outputs=output_schema
# )

# print("Input signature:")
# print(input_schema)

# print("\nOutput signature:")
# print(output_schema)

# COMMAND ----------

### inferring from the error above
## 1. infer the model signature from real predictions

import mlflow
import numpy as np
from mlflow.models import infer_signature

# Use a small sample from the existing test data
signature_sample = test_df.select(
    *FEATURE_COLUMNS
).limit(5)

# Generate actual pipeline outputs
signature_predictions = rf_model.transform(signature_sample)

# Match the six model inputs
signature_inputs = signature_sample.toPandas()

# Capture the pipeline's actual output columns
signature_outputs = signature_predictions.select(
    "prediction",
    "probability"
).toPandas()

# Infer the signature from actual inputs and outputs
signature = infer_signature(
    signature_inputs,
    signature_outputs
)

print("=== INFERRED MODEL SIGNATURE ===")
print(signature)

# COMMAND ----------

## inspect the spark prediction schema
print("=== MODEL OUTPUT SCHEMA ===")

rf_model.transform(
    test_df.select(*FEATURE_COLUMNS).limit(5)
).select(
    "prediction",
    "probability",
    "rawPrediction"
).printSchema()

print("\n=== SAMPLE OUTPUT VALUES ===")

rf_model.transform(
    test_df.select(*FEATURE_COLUMNS).limit(5)
).select(
    "prediction",
    "probability",
    "rawPrediction"
).show(truncate=False)

# COMMAND ----------

## create an eplicit signature
import mlflow
import numpy as np

from mlflow.models import ModelSignature
from mlflow.types import Schema, ColSpec, DataType

# Use stable, explicit input types matching the feature table
input_schema = Schema([
    ColSpec(DataType.long, "views_first3"),
    ColSpec(DataType.long, "carts_first3"),
    ColSpec(DataType.long, "unique_products_first3"),
    ColSpec(DataType.long, "unique_categories_first3"),
    ColSpec(DataType.double, "avg_price_first3"),
    ColSpec(DataType.long, "elapsed_seconds_first3")
])

# Simplified output contract for a downstream application
output_schema = Schema([
    ColSpec(DataType.double, "prediction"),
    ColSpec(DataType.double, "purchase_probability")
])

signature = ModelSignature(
    inputs=input_schema,
    outputs=output_schema
)

print("=== EXPLICIT MODEL SIGNATURE ===")
print(signature)


# COMMAND ----------

## verify application specific prediction output
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

# Apply the existing model to a small sample
sample_predictions = rf_model.transform(
    test_df.select(*FEATURE_COLUMNS).limit(10)
)

# Convert native Spark ML outputs to application-friendly columns
inference_sample = sample_predictions.select(
    *FEATURE_COLUMNS,
    F.col("prediction").alias("model_class"),
    vector_to_array("probability")[1].alias("purchase_probability")
).withColumn(
    "will_predict_purchase",
    (
        F.col("purchase_probability") >= F.lit(0.20)
    ).cast("integer")
)

print("=== APPLICATION-FACING INFERENCE OUTPUT ===")
inference_sample.select(
    "purchase_probability",
    "will_predict_purchase"
).show(truncate=False)

print("=== OUTPUT SCHEMA ===")
inference_sample.select(
    "purchase_probability",
    "will_predict_purchase"
).printSchema()

# COMMAND ----------

# ## 3. log a signature that matches the raw spark pipeline
# from mlflow.models import ModelSignature
# from mlflow.types import Schema, ColSpec, DataType

# input_schema = Schema([
#     ColSpec(DataType.long, "views_first3"),
#     ColSpec(DataType.long, "carts_first3"),
#     ColSpec(DataType.long, "unique_products_first3"),
#     ColSpec(DataType.long, "unique_categories_first3"),
#     ColSpec(DataType.double, "avg_price_first3"),
#     ColSpec(DataType.long, "elapsed_seconds_first3")
# ])

# output_schema = Schema([
#     ColSpec(DataType.double, "prediction"),
#     ColSpec(DataType.array(DataType.double), "probability"),
#     ColSpec(DataType.array(DataType.double), "rawPrediction")
# ])

# spark_model_signature = ModelSignature(
#     inputs=input_schema,
#     outputs=output_schema
# )

# print(spark_model_signature)

# COMMAND ----------

### Error fix
## 1. fix the signature definition
print("=== SESSION CHECK ===")

print("rf_model available:", "rf_model" in globals())
print("FEATURE_COLUMNS available:", "FEATURE_COLUMNS" in globals())
print("MLFLOW_TMP_DIR available:", "MLFLOW_TMP_DIR" in globals())

import mlflow
print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())

# COMMAND ----------

## 1. create a Pyfunc Wrapper
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

class PurchaseIntentWrapper(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.threshold = 0.20

    def predict(self, context, model_input, params=None):
        # This wrapper uses the already-trained Spark model
        spark = globals()["spark"]
        rf_model = globals()["rf_model"]

        input_spark_df = spark.createDataFrame(model_input)

        predictions = rf_model.transform(input_spark_df)

        output_df = predictions.select(
            vector_to_array("probability")[1].alias(
                "purchase_probability"
            )
        )

        probabilities = [
            row["purchase_probability"]
            for row in output_df.collect()
        ]

        return pd.DataFrame({
            "purchase_probability": probabilities,
            "will_predict_purchase": (
                np.array(probabilities) >= self.threshold
            ).astype(int)
        })

print("PurchaseIntentWrapper defined.")

# COMMAND ----------

## verify the model artifact url
import mlflow

RUN_ID = "d2f03fab5b884a5e97a2bdf6f3c7b90a"

model_uri = f"runs:/{RUN_ID}/model"

print("Existing model URI:", model_uri)

client = mlflow.tracking.MlflowClient()
run = client.get_run(RUN_ID)

print("Run status:", run.info.status)
print("Artifact URI:", run.info.artifact_uri)

for artifact in client.list_artifacts(RUN_ID, "model"):
    print(artifact.path, "| directory:", artifact.is_dir)

# COMMAND ----------

## register the existing spark model
import mlflow
from mlflow import MlflowClient

RUN_ID = "d2f03fab5b884a5e97a2bdf6f3c7b90a"
MODEL_URI = f"runs:/{RUN_ID}/model"

REGISTERED_MODEL_NAME = (
    "ecommerce_intelligence.gold.purchase_intent_rf"
)

client = MlflowClient()

print("Model URI:", MODEL_URI)
print("Registered model name:", REGISTERED_MODEL_NAME)

# Check whether the registered model already exists
try:
    existing_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )
    print("Registered model already exists.")
    print("Latest versions:", existing_model.latest_versions)

except Exception as e:
    print("No existing registered model found, or lookup failed:")
    print(str(e)[:500])

# COMMAND ----------

## check the catalog and schema
spark.sql("""
    SHOW SCHEMAS IN ecommerce_intelligence
""").show(truncate=False)

spark.sql("""
    DESCRIBE SCHEMA ecommerce_intelligence.gold
""").show(truncate=False)

# COMMAND ----------

## create a signed model artifact
import mlflow
import mlflow.spark
import numpy as np

from mlflow.models import infer_signature
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

RUN_ID = "d2f03fab5b884a5e97a2bdf6f3c7b90a"
EXPERIMENT_NAME = "/Shared/ecommerce-customer-intelligence-m6"

# Small input example
input_example_spark = test_df.select(
    *FEATURE_COLUMNS
).limit(5)

input_example = input_example_spark.toPandas()

# Convert Spark ML vectors to regular arrays for signature inference
output_example = (
    rf_model.transform(input_example_spark)
    .select(
        "prediction",
        vector_to_array("probability").alias("probability"),
        vector_to_array("rawPrediction").alias("rawPrediction")
    )
    .toPandas()
)

signature = infer_signature(
    input_example,
    output_example
)

print("=== SIGNATURE FOR REGISTRATION ===")
print(signature)

# COMMAND ----------

## log a signed version of the existing model
import mlflow
import mlflow.spark
import json

EXPERIMENT_NAME = "/Shared/ecommerce-customer-intelligence-m6"
MLFLOW_TMP_DIR = "/Volumes/ecommerce_intelligence/bronze/raw_data/mlflow_tmp"

mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(
    run_name="random_forest_purchase_intent_signed"
) as run:

    mlflow.log_params({
        "model_type": "RandomForestClassifier",
        "num_trees": 50,
        "max_depth": 8,
        "seed": 42,
        "selected_threshold": 0.20,
        "feature_columns": json.dumps(FEATURE_COLUMNS),
        "label_column": LABEL_COLUMN,
        "feature_table": "ecommerce_intelligence.gold.purchase_intent_features",
        "prediction_horizon": "later_in_same_derived_session"
    })

    mlflow.log_metrics({
        "validation_roc_auc": 0.6757,
        "validation_pr_auc": 0.2550,
        "validation_f1_at_020": 0.3223,
        "test_roc_auc": 0.6745070840066714,
        "test_pr_auc": 0.24813614010761312,
        "test_f1_at_020": 0.31442853384447705
    })

    mlflow.set_tags({
        "project": "ecommerce-customer-intelligence",
        "milestone": "M6",
        "model_role": "leading_candidate",
        "threshold_selection": "validation_f1"
    })

    mlflow.spark.log_model(
        spark_model=rf_model,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
        dfs_tmpdir=MLFLOW_TMP_DIR
    )

    SIGNED_RUN_ID = run.info.run_id
    print("Signed model run created:", SIGNED_RUN_ID)
    print("Run status:", run.info.status)


# COMMAND ----------

## verify the signed run
import mlflow
from mlflow.tracking import MlflowClient

SIGNED_RUN_ID = "7f1a06d00f4f4f6298dad1bb475a47ce"

client = MlflowClient()
run = client.get_run(SIGNED_RUN_ID)

print("Run status:", run.info.status)
print("Run ID:", run.info.run_id)

model_uri = f"runs:/{SIGNED_RUN_ID}/model"
model_info = mlflow.models.get_model_info(model_uri)

print("\n=== MODEL SIGNATURE ===")
print(model_info.signature)

print("\n=== MODEL ARTIFACTS ===")
for artifact in client.list_artifacts(SIGNED_RUN_ID, "model"):
    print(artifact.path, "| directory:", artifact.is_dir)

# COMMAND ----------

## register the model
import mlflow
from mlflow import MlflowClient

SIGNED_RUN_ID = "7f1a06d00f4f4f6298dad1bb475a47ce"

MODEL_URI = f"runs:/{SIGNED_RUN_ID}/model"
REGISTERED_MODEL_NAME = (
    "ecommerce_intelligence.gold.purchase_intent_rf"
)

client = MlflowClient()

print("Registering model...")
print("Source:", MODEL_URI)
print("Target:", REGISTERED_MODEL_NAME)

model_version = mlflow.register_model(
    model_uri=MODEL_URI,
    name=REGISTERED_MODEL_NAME
)

print("\n=== MODEL REGISTRATION RESULT ===")
print("Registered name:", model_version.name)
print("Version:", model_version.version)
print("Status:", model_version.status)

# COMMAND ----------

## verify the registered model
import mlflow
from mlflow import MlflowClient

MODEL_NAME = "ecommerce_intelligence.gold.purchase_intent_rf"
MODEL_VERSION = "1"

client = MlflowClient()
model_version = client.get_model_version(
    name=MODEL_NAME,
    version=MODEL_VERSION
)

MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

print("=== REGISTERED MODEL VERIFICATION ===")
print("Name:", model_version.name)
print("Version:", model_version.version)
print("Status:", model_version.status)
print("Source run:", model_version.run_id)
print("Model URI:", MODEL_URI)

model_info = mlflow.models.get_model_info(MODEL_URI)

print("\n=== REGISTERED MODEL SIGNATURE ===")
print(model_info.signature)

# COMMAND ----------

## run an interface smoke test
import mlflow
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

MODEL_URI = (
    "models:/ecommerce_intelligence.gold.purchase_intent_rf/1"
)

# Load the registered model artifact
registered_model = mlflow.spark.load_model(MODEL_URI)

print("Registered Spark model loaded successfully.")

# Use five feature rows for a smoke test
smoke_test_input = test_df.select(
    *FEATURE_COLUMNS
).limit(5)

smoke_test_predictions = registered_model.transform(
    smoke_test_input
)

# Extract probabilities and apply the documented threshold
smoke_test_output = smoke_test_predictions.select(
    "prediction",
    vector_to_array("probability")[1].alias(
        "purchase_probability"
    )
).withColumn(
    "will_predict_purchase",
    (
        F.col("purchase_probability") >= F.lit(0.20)
    ).cast("integer")
)

print("=== REGISTERED MODEL SMOKE TEST ===")
smoke_test_output.show(truncate=False)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

