# Databricks notebook source
# we'll divide it into 5 sections:-

# M2_01_Data_Profiling
# │
# ├── 1. Load Bronze table
# ├── 2. Dataset overview
# ├── 3. Behavioral profiling
# ├── 4. Customer / product profiling
# └── 5. Data-quality profiling

# COMMAND ----------

## 1. loading the bronze table
from pyspark.sql import functions as F

BRONZE_TABLE = "ecommerce_intelligence.bronze.clickstream_events"

df = spark.table(BRONZE_TABLE)

df.printSchema()

# COMMAND ----------

df.limit(5).show(truncate=False)

# COMMAND ----------

## 2. Dataset overview
overview = df.agg(
    F.count("*").alias("total_events"),
    F.countDistinct("user_id").alias("unique_users"),
    F.countDistinct("user_session").alias("unique_sessions"),
    F.countDistinct("product_id").alias("unique_products"),
    F.countDistinct("category_id").alias("unique_categories"),
    F.countDistinct("brand").alias("unique_brands")
)

overview.show()

# COMMAND ----------

## event distribution
from pyspark.sql import functions as F
from pyspark.sql.window import Window

event_distribution = (
    df.groupBy("event_type")
      .count()
      .withColumnRenamed("count", "event_count")
)

total_events = df.count()

event_distribution = (
    event_distribution
    .withColumn(
        "percentage",
        F.round(
            F.col("event_count") / F.lit(total_events) * 100,
            2
        )
    )
    .orderBy(F.desc("event_count"))
)

event_distribution.show()

# COMMAND ----------

## temporal profiling, get daily event volume

daily_events = (
    df.groupBy(
        F.to_date("event_time").alias("event_date")
    )
    .agg(
        F.count("*").alias("event_count"),
        F.countDistinct("user_id").alias("active_users"),
        F.countDistinct("user_session").alias("sessions")
    )
    .orderBy("event_date")
)

daily_events.show(31)

# COMMAND ----------

## usser activity summary
user_activity = (
    df.groupBy("user_id")
      .agg(
          F.count("*").alias("total_events"),
          F.countDistinct("user_session").alias("sessions"),
          F.countDistinct("product_id").alias("unique_products_viewed"),
          F.sum(
              F.when(F.col("event_type") == "purchase", 1).otherwise(0)
          ).alias("purchases")
      )
)

user_activity.select(
    "total_events",
    "sessions",
    "unique_products_viewed",
    "purchases"
).summary().show()

# COMMAND ----------

## session level statistics
session_df = df.filter(
    F.col("user_session").isNotNull()
)

session_activity = (
    session_df.groupBy("user_session")
      .agg(
          F.first("user_id").alias("user_id"),
          F.count("*").alias("events"),
          F.countDistinct("product_id").alias("unique_products"),
          F.sum(
              F.when(F.col("event_type") == "view", 1).otherwise(0)
          ).alias("views"),
          F.sum(
              F.when(F.col("event_type") == "cart", 1).otherwise(0)
          ).alias("carts"),
          F.sum(
              F.when(F.col("event_type") == "purchase", 1).otherwise(0)
          ).alias("purchases"),
          F.min("event_time").alias("session_start"),
          F.max("event_time").alias("session_end")
      )
)

# COMMAND ----------

## adding duration
session_activity = session_activity.withColumn(
    "session_duration_seconds",
    F.col("session_end").cast("long") -
    F.col("session_start").cast("long")
)

# COMMAND ----------

## now profile it
session_activity.select(
    "events",
    "unique_products",
    "views",
    "carts",
    "purchases",
    "session_duration_seconds"
).summary().show()

# COMMAND ----------

## understand purchasing sessions

session_funnel = session_activity.agg(
    F.count("*").alias("total_sessions"),
    F.sum(
        F.when(F.col("views") > 0, 1).otherwise(0)
    ).alias("sessions_with_views"),
    F.sum(
        F.when(F.col("carts") > 0, 1).otherwise(0)
    ).alias("sessions_with_cart"),
    F.sum(
        F.when(F.col("purchases") > 0, 1).otherwise(0)
    ).alias("sessions_with_purchase")
)

session_funnel.show()

# COMMAND ----------

## calculate session conversion rates

session_funnel_rates = session_funnel.select(
    "*",
    F.round(
        F.col("sessions_with_cart") /
        F.col("sessions_with_views") * 100,
        2
    ).alias("view_to_cart_session_rate"),
    F.round(
        F.col("sessions_with_purchase") /
        F.col("sessions_with_cart") * 100,
        2
    ).alias("cart_to_purchase_session_rate"),
    F.round(
        F.col("sessions_with_purchase") /
        F.col("sessions_with_views") * 100,
        2
    ).alias("view_to_purchase_session_rate")
)

session_funnel_rates.show()

# COMMAND ----------

## session duration

session_activity.select(
    "session_duration_seconds"
).summary().show()

# COMMAND ----------

## Let's validate whether the huge session durations are caused by sessions spanning very long periods.

long_sessions = (
    session_activity
    .filter(F.col("session_duration_seconds") > 3600)
    .agg(
        F.count("*").alias("sessions_over_1_hour"),
        F.sum(
            F.when(
                F.col("session_duration_seconds") > 86400,
                1
            ).otherwise(0)
        ).alias("sessions_over_24_hours"),
        F.max("session_duration_seconds").alias("max_duration_seconds")
    )
)

long_sessions.show()

# COMMAND ----------

session_duration_buckets = (
    session_activity
    .withColumn(
        "duration_bucket",
        F.when(F.col("session_duration_seconds") == 0, "0 sec")
         .when(F.col("session_duration_seconds") <= 60, "1-60 sec")
         .when(F.col("session_duration_seconds") <= 300, "61-300 sec")
         .when(F.col("session_duration_seconds") <= 1800, "301-1800 sec")
         .when(F.col("session_duration_seconds") <= 3600, "1801-3600 sec")
         .when(F.col("session_duration_seconds") <= 86400, "1-24 hours")
         .otherwise(">24 hours")
    )
    .groupBy("duration_bucket")
    .count()
    .orderBy("duration_bucket")
)

session_duration_buckets.show()

# COMMAND ----------

## longest session

longest_sessions = (
    session_activity
    .select(
        "user_session",
        "user_id",
        "events",
        "unique_products",
        "views",
        "carts",
        "purchases",
        "session_start",
        "session_end",
        "session_duration_seconds"
    )
    .orderBy(
        F.desc("session_duration_seconds")
    )
    .limit(10)
)

longest_sessions.show(
    10,
    truncate=False
)

# COMMAND ----------

## lets get the id of the longest session

longest_session_id = (
    session_activity
    .orderBy(F.desc("session_duration_seconds"))
    .select("user_session")
    .first()["user_session"]
)

print(longest_session_id)

# COMMAND ----------

longest_session_events = (
    session_df
    .filter(F.col("user_session") == longest_session_id)
    .select(
        "event_time",
        "event_type",
        "product_id",
        "category_code",
        "brand",
        "price",
        "user_id"
    )
    .orderBy("event_time")
)

longest_session_events.show(
    100,
    truncate=False
)

# COMMAND ----------

## product behaviour

product_activity = (
    df.groupBy("product_id")
      .agg(
          F.count("*").alias("events"),

          F.sum(
              F.when(F.col("event_type") == "view", 1).otherwise(0)
          ).alias("views"),

          F.sum(
              F.when(F.col("event_type") == "cart", 1).otherwise(0)
          ).alias("carts"),

          F.sum(
              F.when(F.col("event_type") == "purchase", 1).otherwise(0)
          ).alias("purchases"),

          F.countDistinct("user_id").alias("unique_users"),

          F.avg("price").alias("avg_price")
      )
)

# COMMAND ----------

## inspecting the distrobution

product_activity.select(
    "events",
    "views",
    "carts",
    "purchases",
    "unique_users",
    "avg_price"
).summary().show()

# COMMAND ----------

## most interacted with product
top_products = (
    product_activity
    .orderBy(F.desc("events"))
    .limit(20)
)

top_products.show(truncate=False)

# COMMAND ----------

## Category behaviour

category_activity = (
    df.groupBy("category_id")
      .agg(
          F.count("*").alias("events"),

          F.countDistinct("product_id").alias("unique_products"),

          F.countDistinct("user_id").alias("unique_users"),

          F.sum(
              F.when(F.col("event_type") == "view", 1).otherwise(0)
          ).alias("views"),

          F.sum(
              F.when(F.col("event_type") == "cart", 1).otherwise(0)
          ).alias("carts"),

          F.sum(
              F.when(F.col("event_type") == "purchase", 1).otherwise(0)
          ).alias("purchases"),

          F.avg("price").alias("avg_price")
      )
)

# COMMAND ----------

category_activity.orderBy(
    F.desc("events")
).show(20, truncate=False)

# COMMAND ----------

## Validate event types

event_type_quality = (
    df.groupBy("event_type")
      .agg(F.count("*").alias("event_count"))
      .orderBy(F.desc("event_count"))
)

event_type_quality.show(truncate=False)

# COMMAND ----------

## Check nulls and invalid prices

quality_summary = df.agg(
    F.count("*").alias("total_rows"),

    F.sum(
        F.when(F.col("event_time").isNull(), 1).otherwise(0)
    ).alias("null_event_time"),

    F.sum(
        F.when(F.col("event_type").isNull(), 1).otherwise(0)
    ).alias("null_event_type"),

    F.sum(
        F.when(F.col("product_id").isNull(), 1).otherwise(0)
    ).alias("null_product_id"),

    F.sum(
        F.when(F.col("category_id").isNull(), 1).otherwise(0)
    ).alias("null_category_id"),

    F.sum(
        F.when(F.col("category_code").isNull(), 1).otherwise(0)
    ).alias("null_category_code"),

    F.sum(
        F.when(F.col("brand").isNull(), 1).otherwise(0)
    ).alias("null_brand"),

    F.sum(
        F.when(F.col("price").isNull(), 1).otherwise(0)
    ).alias("null_price"),

    F.sum(
        F.when(F.col("price") <= 0, 1).otherwise(0)
    ).alias("nonpositive_price"),

    F.sum(
        F.when(F.col("user_id").isNull(), 1).otherwise(0)
    ).alias("null_user_id"),

    F.sum(
        F.when(F.col("user_session").isNull(), 1).otherwise(0)
    ).alias("null_user_session")
)

quality_summary.show(truncate=False)

# COMMAND ----------

## Validate session-to-user consistency

session_user_quality = (
    df.filter(F.col("user_session").isNotNull())
      .groupBy("user_session")
      .agg(
          F.countDistinct("user_id").alias("distinct_users")
      )
)

session_user_quality_summary = session_user_quality.agg(
    F.count("*").alias("total_sessions"),

    F.sum(
        F.when(F.col("distinct_users") > 1, 1).otherwise(0)
    ).alias("sessions_with_multiple_users"),

    F.max("distinct_users").alias("max_users_per_session")
)

session_user_quality_summary.show()

# COMMAND ----------

## Check whether prices vary within products

product_price_quality = (
    df.groupBy("product_id")
      .agg(
          F.min("price").alias("min_price"),
          F.max("price").alias("max_price")
      )
)

product_price_summary = product_price_quality.agg(
    F.count("*").alias("total_products"),

    F.sum(
        F.when(
            F.col("min_price") != F.col("max_price"), 1
        ).otherwise(0)
    ).alias("products_with_price_variation"),

    F.max(
        F.col("max_price") - F.col("min_price")
    ).alias("max_price_range")
)

product_price_summary.show()

# COMMAND ----------

## inspect the affected sections:-

multi_user_sessions = (
    df.filter(F.col("user_session").isNotNull())
      .groupBy("user_session")
      .agg(
          F.countDistinct("user_id").alias("distinct_users"),
          F.collect_set("user_id").alias("user_ids"),
          F.count("*").alias("event_count")
      )
      .filter(F.col("distinct_users") > 1)
      .orderBy(F.desc("event_count"))
)

multi_user_sessions.show(20, truncate=False)

# COMMAND ----------

##inspect non-positve prices
nonpositive_price_summary = (
    df.filter(F.col("price") <= 0)
      .groupBy("price")
      .agg(
          F.count("*").alias("event_count"),
          F.countDistinct("product_id").alias("unique_products"),
          F.countDistinct("user_id").alias("unique_users")
      )
      .orderBy("price")
)

nonpositive_price_summary.show(50, truncate=False)

# COMMAND ----------

## inspect the event types

nonpositive_price_events = (
    df.filter(F.col("price") <= 0)
      .groupBy("event_type")
      .agg(
          F.count("*").alias("event_count"),
          F.countDistinct("product_id").alias("unique_products")
      )
      .orderBy(F.desc("event_count"))
)

nonpositive_price_events.show(truncate=False)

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

