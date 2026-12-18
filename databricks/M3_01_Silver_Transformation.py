# Databricks notebook source
## Design the silver layer


# COMMAND ----------

## load bronze table

from pyspark.sql import functions as F
from pyspark.sql.window import Window

BRONZE_TABLE = "ecommerce_intelligence.bronze.clickstream_events"
SILVER_TABLE = "ecommerce_intelligence.silver.clickstream_events"

bronze_df = spark.table(BRONZE_TABLE)

print("Bronze schema:")
bronze_df.printSchema()

print("Bronze row count:")
print(bronze_df.count())


# COMMAND ----------

## check the source values before transformation

bronze_df.select(
    F.count("*").alias("total_rows"),
    F.sum(
        F.when(F.col("event_time").isNull(), 1).otherwise(0)
    ).alias("null_event_time"),
    F.sum(
        F.when(F.col("event_type").isNull(), 1).otherwise(0)
    ).alias("null_event_type"),
    F.sum(
        F.when(F.col("price") <= 0, 1).otherwise(0)
    ).alias("nonpositive_price"),
    F.sum(
        F.when(F.col("user_session").isNull(), 1).otherwise(0)
    ).alias("null_user_session")
).show(truncate=False)


# COMMAND ----------

## Identify ambiguous source sessions
## identify source sessions associated with multiple users

session_user_counts = (
    bronze_df
    .filter(F.col("user_session").isNotNull())
    .groupBy("user_session")
    .agg(
        F.countDistinct("user_id").alias("distinct_users")
    )
)

multi_user_session_ids = (
    session_user_counts
    .filter(F.col("distinct_users") > 1)
    .select("user_session")
)

print("Multi-user source session count:")
print(multi_user_session_ids.count())


# COMMAND ----------

## build the silver transformation


silver_df = (
    bronze_df

    # Standardize event-type formatting.
    .withColumn(
        "event_type",
        F.lower(F.trim(F.col("event_type")))
    )

    # Quality flags.
    .withColumn(
        "is_valid_event_type",
        F.col("event_type").isin("view", "cart", "purchase")
    )
    .withColumn(
        "is_nonpositive_price",
        F.col("price").isNull() | (F.col("price") <= 0)
    )
    .withColumn(
        "is_missing_source_session",
        F.col("user_session").isNull()
    )
    .withColumn(
        "is_missing_category_code",
        F.col("category_code").isNull()
    )
    .withColumn(
        "is_missing_brand",
        F.col("brand").isNull()
    )
    .withColumn(
        "is_missing_event_time",
        F.col("event_time").isNull()
    )
    .withColumn(
        "is_missing_product_id",
        F.col("product_id").isNull()
    )
    .withColumn(
        "is_missing_user_id",
        F.col("user_id").isNull()
    )

    # Preserve the original source session value and mark ambiguity.
    .join(
        F.broadcast(
            multi_user_session_ids.withColumn(
                "is_multi_user_source_session",
                F.lit(True)
            )
        ),
        on="user_session",
        how="left"
    )
    .withColumn(
        "is_multi_user_source_session",
        F.coalesce(
            F.col("is_multi_user_source_session"),
            F.lit(False)
        )
    )
)

print("Silver DataFrame created.")
print("Columns:", len(silver_df.columns))


# COMMAND ----------

## inspect the transformed schema and sample

silver_df.printSchema()

silver_df.select(
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "brand",
    "price",
    "user_id",
    "user_session",
    "is_valid_event_type",
    "is_nonpositive_price",
    "is_missing_source_session",
    "is_multi_user_source_session"
).show(10, truncate=False)


# COMMAND ----------

## save the silver delta table

(
    silver_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_TABLE)
)

print(f"Silver table created: {SILVER_TABLE}")


# COMMAND ----------

## verify the silver table

silver_check = spark.table(SILVER_TABLE)

print("Bronze rows:", bronze_df.count())
print("Silver rows:", silver_check.count())

silver_check.groupBy("event_type").count().show()

silver_check.agg(
    F.sum(
        F.when(F.col("is_nonpositive_price"), 1).otherwise(0)
    ).alias("nonpositive_price_rows"),
    F.sum(
        F.when(F.col("is_missing_source_session"), 1).otherwise(0)
    ).alias("missing_session_rows"),
    F.sum(
        F.when(F.col("is_multi_user_source_session"), 1).otherwise(0)
    ).alias("multi_user_session_rows")
).show()


# COMMAND ----------

## validate silver data quality

silver_check = spark.table(SILVER_TABLE)

silver_check.agg(
    F.count("*").alias("total_rows"),

    F.sum(
        F.when(~F.col("is_valid_event_type"), 1).otherwise(0)
    ).alias("invalid_event_type_rows"),

    F.sum(
        F.when(
            F.col("is_nonpositive_price"),
            1
        ).otherwise(0)
    ).alias("nonpositive_price_rows"),

    F.sum(
        F.when(
            F.col("is_missing_source_session"),
            1
        ).otherwise(0)
    ).alias("missing_session_rows"),

    F.sum(
        F.when(
            F.col("is_missing_category_code"),
            1
        ).otherwise(0)
    ).alias("missing_category_code_rows"),

    F.sum(
        F.when(
            F.col("is_missing_brand"),
            1
        ).otherwise(0)
    ).alias("missing_brand_rows"),

    F.sum(
        F.when(
            F.col("is_multi_user_source_session"),
            1
        ).otherwise(0)
    ).alias("multi_user_session_event_rows")
).show(truncate=False)


# COMMAND ----------



# COMMAND ----------

