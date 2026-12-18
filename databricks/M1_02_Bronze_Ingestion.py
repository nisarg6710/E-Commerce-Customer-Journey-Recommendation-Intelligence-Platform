# Databricks notebook source
from pyspark.sql.types import (
    StructType,
    StructField,
    TimestampType,
    StringType,
    LongType,
    DoubleType
)

clickstream_schema = StructType([
    StructField("event_time", TimestampType(), True),
    StructField("event_type", StringType(), True),
    StructField("product_id", LongType(), True),
    StructField("category_id", LongType(), True),
    StructField("category_code", StringType(), True),
    StructField("brand", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("user_id", LongType(), True),
    StructField("user_session", StringType(), True)
])

# COMMAND ----------

RAW_PATH = "/Volumes/ecommerce_intelligence/bronze/raw_data/2019-Oct.csv"

raw_df = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("mode", "PERMISSIVE")
    .schema(clickstream_schema)
    .load(RAW_PATH)
)

# COMMAND ----------

raw_df.printSchema()

# COMMAND ----------

raw_df.show(10, truncate=False)

# COMMAND ----------

## event types

raw_df.groupBy("event_type").count().orderBy("count", ascending=False).show()

# COMMAND ----------

## time range

raw_df.select(
    "event_time"
).agg(
    {"event_time": "min"}
).show()

raw_df.select(
    "event_time"
).agg(
    {"event_time": "max"}
).show()

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

raw_df.groupBy("event_type").count().orderBy(
    F.desc("count")
).show()

# COMMAND ----------

# This is two Spark actions, so it scans the data twice. We can do it more efficiently as one aggregation:

raw_df.select(
    F.min("event_time").alias("min_event_time"),
    F.max("event_time").alias("max_event_time")
).show()

# COMMAND ----------

## checking null values

null_counts = raw_df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in raw_df.columns
])

null_counts.show()

# COMMAND ----------

## price statistics

raw_df.select("price").summary().show()

# COMMAND ----------

bronze_df = (
    raw_df
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_source_file", F.lit("2019-Oct.csv"))
)

# COMMAND ----------

## inspecting
bronze_df.printSchema()

# COMMAND ----------

## delta table

BRONZE_TABLE = "ecommerce_intelligence.bronze.clickstream_events"

(
    bronze_df
    .write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(BRONZE_TABLE)
)

# COMMAND ----------

## verifying the delta table

spark.sql("""
    SELECT COUNT(*) AS total_events
    FROM ecommerce_intelligence.bronze.clickstream_events
""").show()

# COMMAND ----------

spark.sql("""
    SELECT *
    FROM ecommerce_intelligence.bronze.clickstream_events
    LIMIT 10
""").show(truncate=False)

# COMMAND ----------

spark.sql("""
    DESCRIBE DETAIL ecommerce_intelligence.bronze.clickstream_events
""").show(truncate=False)

# COMMAND ----------



# COMMAND ----------

