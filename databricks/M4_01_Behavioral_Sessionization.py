# Databricks notebook source
## validate silver input


from pyspark.sql import functions as F

SILVER_TABLE = "ecommerce_intelligence.silver.clickstream_events"

silver_df = spark.table(SILVER_TABLE)

print("=== M4: BEHAVIORAL SESSIONIZATION ===")
print("Silver rows:", silver_df.count())

print("\nRequired column validation:")
required_columns = [
    "event_time",
    "event_type",
    "user_id",
    "product_id",
    "category_id",
    "price",
    "user_session"
]

missing_columns = [
    col for col in required_columns
    if col not in silver_df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("All required columns are present.")

print("\nEvent timestamp range:")
silver_df.agg(
    F.min("event_time").alias("first_event"),
    F.max("event_time").alias("last_event")
).show(truncate=False)

print("\nNull checks:")
silver_df.agg(
    F.sum(F.col("event_time").isNull().cast("long"))
        .alias("null_event_time"),
    F.sum(F.col("user_id").isNull().cast("long"))
        .alias("null_user_id"),
    F.sum(F.col("user_session").isNull().cast("long"))
        .alias("null_source_session")
).show()


# COMMAND ----------

## identifies session boundries without yet writing a new table

from pyspark.sql import functions as F
from pyspark.sql.window import Window

INACTIVITY_MINUTES = 30

# Deterministic ordering using available source columns.
# Exact event order cannot be recovered for otherwise identical rows.
event_order = [
    F.col("event_time").asc(),
    F.col("event_type").asc(),
    F.col("product_id").asc(),
    F.col("category_id").asc(),
    F.col("price").asc(),
    F.col("user_session").asc_nulls_first()
]

user_window = (
    Window
    .partitionBy("user_id")
    .orderBy(*event_order)
)

session_window = (
    user_window
    .rowsBetween(Window.unboundedPreceding, Window.currentRow)
)

sessionized_df = (
    silver_df
    .withColumn(
        "previous_event_time",
        F.lag("event_time").over(user_window)
    )
    .withColumn(
        "gap_seconds",
        F.col("event_time").cast("long")
        - F.col("previous_event_time").cast("long")
    )
    .withColumn(
        "is_new_session",
        F.when(
            F.col("previous_event_time").isNull()
            | (
                F.col("gap_seconds")
                > INACTIVITY_MINUTES * 60
            ),
            1
        ).otherwise(0)
    )
    .withColumn(
        "derived_session_number",
        F.sum("is_new_session").over(session_window)
    )
)

print("Session-boundary calculation completed.")
print("Rows:", sessionized_df.count())

print("\nBoundary flag distribution:")
sessionized_df.groupBy("is_new_session").count().show()

print("\nGap statistics (seconds):")
sessionized_df.filter(
    F.col("previous_event_time").isNotNull()
).agg(
    F.min("gap_seconds").alias("min_gap_seconds"),
    F.expr("percentile_approx(gap_seconds, 0.5)")
        .alias("median_gap_seconds"),
    F.expr("percentile_approx(gap_seconds, 0.9)")
        .alias("p90_gap_seconds"),
    F.max("gap_seconds").alias("max_gap_seconds")
).show()


# COMMAND ----------

## validate the derived sessions


print("=== DERIVED SESSION VALIDATION ===")

# Each user/session-number pair should identify one session.
derived_session_count = (
    sessionized_df
    .select("user_id", "derived_session_number")
    .distinct()
    .count()
)

print("Distinct derived sessions:", derived_session_count)

print("\nEvents per derived session:")
session_stats = (
    sessionized_df
    .groupBy("user_id", "derived_session_number")
    .agg(
        F.count("*").alias("event_count"),
        F.min("event_time").alias("session_start"),
        F.max("event_time").alias("session_end"),
        F.sum(
            F.when(F.col("event_type") == "view", 1).otherwise(0)
        ).alias("views"),
        F.sum(
            F.when(F.col("event_type") == "cart", 1).otherwise(0)
        ).alias("carts"),
        F.sum(
            F.when(F.col("event_type") == "purchase", 1).otherwise(0)
        ).alias("purchases")
    )
    .withColumn(
        "duration_seconds",
        F.col("session_end").cast("long")
        - F.col("session_start").cast("long")
    )
)

session_stats.agg(
    F.count("*").alias("session_count"),
    F.avg("event_count").alias("avg_events_per_session"),
    F.expr("percentile_approx(event_count, 0.5)")
        .alias("median_events_per_session"),
    F.max("event_count").alias("max_events_per_session"),
    F.expr("percentile_approx(duration_seconds, 0.5)")
        .alias("median_duration_seconds"),
    F.max("duration_seconds").alias("max_duration_seconds")
).show(truncate=False)

print("\nSample derived sessions:")
session_stats.orderBy(
    F.col("event_count").desc()
).show(10, truncate=False)


# COMMAND ----------

## build the sessionized silver table

from pyspark.sql import functions as F

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

sessionized_final_df = (
    sessionized_df
    .withColumn(
        "derived_session_id",
        F.concat(
            F.col("user_id").cast("string"),
            F.lit("_"),
            F.col("derived_session_number").cast("string")
        )
    )
)

(
    sessionized_final_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SESSIONIZED_TABLE)
)

print("Sessionized Silver table saved:", SESSIONIZED_TABLE)


# COMMAND ----------

## verify the saved table

saved_sessions_df = spark.table(SESSIONIZED_TABLE)

print("=== SESSIONIZED TABLE VERIFICATION ===")
print("Saved rows:", saved_sessions_df.count())

print("\nDistinct derived sessions:")
saved_sessions_df.select(
    "derived_session_id"
).distinct().count()

print("\nSession boundary counts:")
saved_sessions_df.groupBy(
    "is_new_session"
).count().show()

print("\nSample records:")
saved_sessions_df.select(
    "user_id",
    "event_time",
    "event_type",
    "previous_event_time",
    "gap_seconds",
    "is_new_session",
    "derived_session_number",
    "derived_session_id"
).orderBy(
    "user_id",
    "event_time"
).show(10, truncate=False)


# COMMAND ----------

##confirm unique session id

from pyspark.sql import functions as F

saved_sessions_df = spark.table(
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

print("=== FINAL SESSION ID VALIDATION ===")

distinct_session_ids = (
    saved_sessions_df
    .select("derived_session_id")
    .distinct()
    .count()
)

distinct_user_session_pairs = (
    saved_sessions_df
    .select("user_id", "derived_session_number")
    .distinct()
    .count()
)

print("Distinct derived session IDs:", distinct_session_ids)
print("Distinct user/session pairs:", distinct_user_session_pairs)

print("\nExpected session count: 7,796,425")
print(
    "Session count matches:",
    distinct_session_ids == 7796425
)

print(
    "ID and user/session pair counts match:",
    distinct_session_ids == distinct_user_session_pairs
)


# COMMAND ----------

## step-8: build the session level gold table

from pyspark.sql import functions as F

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

SESSION_GOLD_TABLE = (
    "ecommerce_intelligence.gold.customer_sessions"
)

sessionized_df = spark.table(SESSIONIZED_TABLE)

session_gold_df = (
    sessionized_df
    .groupBy(
        "derived_session_id",
        "user_id",
        "derived_session_number"
    )
    .agg(
        F.min("event_time").alias("session_start"),
        F.max("event_time").alias("session_end"),
        F.count("*").alias("event_count"),

        F.sum(
            F.when(F.col("event_type") == "view", 1).otherwise(0)
        ).alias("view_count"),

        F.sum(
            F.when(F.col("event_type") == "cart", 1).otherwise(0)
        ).alias("cart_count"),

        F.sum(
            F.when(F.col("event_type") == "purchase", 1).otherwise(0)
        ).alias("purchase_count"),

        F.countDistinct("product_id").alias("unique_products"),
        F.countDistinct("category_id").alias("unique_categories"),
        F.countDistinct("brand").alias("unique_brands"),

        F.avg("price").alias("avg_observed_price"),
        F.sum(
            F.when(F.col("is_nonpositive_price"), 1).otherwise(0)
        ).alias("nonpositive_price_event_count"),

        F.max("is_multi_user_source_session")
            .alias("has_multi_user_source_session")
    )
    .withColumn(
        "session_duration_seconds",
        F.col("session_end").cast("long")
        - F.col("session_start").cast("long")
    )
    .withColumn(
        "has_view",
        F.col("view_count") > 0
    )
    .withColumn(
        "has_cart",
        F.col("cart_count") > 0
    )
    .withColumn(
        "has_purchase",
        F.col("purchase_count") > 0
    )
)

(
    session_gold_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SESSION_GOLD_TABLE)
)

print("Gold session table saved:", SESSION_GOLD_TABLE)


# COMMAND ----------

## validate gold session table

session_gold_check = spark.table(
    "ecommerce_intelligence.gold.customer_sessions"
)

print("=== GOLD SESSION TABLE VALIDATION ===")
print("Gold session rows:", session_gold_check.count())

print("\nSession-level summary:")
session_gold_check.agg(
    F.sum("event_count").alias("total_events"),
    F.sum("view_count").alias("total_views"),
    F.sum("cart_count").alias("total_carts"),
    F.sum("purchase_count").alias("total_purchases"),
    F.avg("event_count").alias("avg_events_per_session"),
    F.expr("percentile_approx(event_count, 0.5)")
        .alias("median_events_per_session"),
    F.avg("session_duration_seconds").alias("avg_duration_seconds"),
    F.expr("percentile_approx(session_duration_seconds, 0.5)")
        .alias("median_duration_seconds")
).show(truncate=False)

print("\nPurchase presence:")
session_gold_check.groupBy("has_purchase").count().show()

print("\nSample sessions:")
session_gold_check.orderBy(
    F.col("event_count").desc()
).show(10, truncate=False)


# COMMAND ----------



# COMMAND ----------

