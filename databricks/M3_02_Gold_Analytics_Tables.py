# Databricks notebook source
##load silver

from pyspark.sql import functions as F

SILVER_TABLE = "ecommerce_intelligence.silver.clickstream_events"

PRODUCT_GOLD = "ecommerce_intelligence.gold.product_performance"
CATEGORY_GOLD = "ecommerce_intelligence.gold.category_performance"
DAILY_GOLD = "ecommerce_intelligence.gold.daily_performance"

silver_df = spark.table(SILVER_TABLE)

print("Silver rows:", silver_df.count())


# COMMAND ----------

## create the product performance table

product_gold_df = (
    silver_df
    .groupBy("product_id")
    .agg(
        F.count("*").alias("total_events"),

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

        F.avg("price").alias("avg_observed_price"),

        F.min("price").alias("min_observed_price"),

        F.max("price").alias("max_observed_price")
    )
)

(
    product_gold_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(PRODUCT_GOLD)
)

print("Created:", PRODUCT_GOLD)


# COMMAND ----------

## Create the category performance table

category_gold_df = (
    silver_df
    .groupBy("category_id")
    .agg(
        F.count("*").alias("total_events"),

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

        F.avg("price").alias("avg_observed_price")
    )
)

(
    category_gold_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(CATEGORY_GOLD)
)

print("Created:", CATEGORY_GOLD)


# COMMAND ----------

## Create the daily performance table

daily_gold_df = (
    silver_df
    .groupBy(F.to_date("event_time").alias("event_date"))
    .agg(
        F.count("*").alias("total_events"),

        F.countDistinct("user_id").alias("active_users"),

        F.countDistinct("user_session").alias("source_sessions"),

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
)

(
    daily_gold_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(DAILY_GOLD)
)

print("Created:", DAILY_GOLD)


# COMMAND ----------

## Verify the three Gold tables

product_check = spark.table(PRODUCT_GOLD)
category_check = spark.table(CATEGORY_GOLD)
daily_check = spark.table(DAILY_GOLD)

print("Product rows:", product_check.count())
print("Category rows:", category_check.count())
print("Daily rows:", daily_check.count())

print("\nTop 10 products:")
product_check.orderBy(
    F.desc("total_events")
).show(10, truncate=False)

print("\nTop 10 categories:")
category_check.orderBy(
    F.desc("total_events")
).show(10, truncate=False)

print("\nDaily performance:")
daily_check.orderBy("event_date").show(31, truncate=False)


# COMMAND ----------

## final gold reconcilliation

from pyspark.sql import functions as F

product_check = spark.table(PRODUCT_GOLD)
category_check = spark.table(CATEGORY_GOLD)
daily_check = spark.table(DAILY_GOLD)

print("=== GOLD RECONCILIATION ===")

product_check.agg(
    F.sum("total_events").alias("product_events"),
    F.sum("views").alias("product_views"),
    F.sum("carts").alias("product_carts"),
    F.sum("purchases").alias("product_purchases")
).show()

category_check.agg(
    F.sum("total_events").alias("category_events"),
    F.sum("views").alias("category_views"),
    F.sum("carts").alias("category_carts"),
    F.sum("purchases").alias("category_purchases")
).show()

daily_check.agg(
    F.sum("total_events").alias("daily_events"),
    F.sum("views").alias("daily_views"),
    F.sum("carts").alias("daily_carts"),
    F.sum("purchases").alias("daily_purchases")
).show()


# COMMAND ----------



# COMMAND ----------

