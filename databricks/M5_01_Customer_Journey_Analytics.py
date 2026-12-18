# Databricks notebook source
## load the sessionized event table and inspect the event type for one session

from pyspark.sql import functions as F

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

SESSION_GOLD_TABLE = (
    "ecommerce_intelligence.gold.customer_sessions"
)

events_df = spark.table(SESSIONIZED_TABLE)
sessions_df = spark.table(SESSION_GOLD_TABLE)

print("=== M5: CUSTOMER JOURNEY ANALYTICS ===")
print("Event-level table:", SESSIONIZED_TABLE)
print("Session-level table:", SESSION_GOLD_TABLE)

print("\nEvent rows:", events_df.count())
print("Session rows:", sessions_df.count())

print("\nEvent distribution:")
events_df.groupBy("event_type").count().orderBy(
    "event_type"
).show()

print("\nExample session with a purchase:")
purchase_session = (
    sessions_df
    .filter(F.col("has_purchase"))
    .orderBy(F.col("event_count").desc())
    .select("derived_session_id")
    .first()
)

if purchase_session is not None:
    (
        events_df
        .filter(
            F.col("derived_session_id")
            == purchase_session["derived_session_id"]
        )
        .select(
            "derived_session_id",
            "event_time",
            "event_type",
            "product_id",
            "category_id",
            "price"
        )
        .orderBy(
            "event_time",
            "event_type",
            "product_id",
            "category_id",
            "price"
        )
        .show(30, truncate=False)
    )


# COMMAND ----------

## step-2 : calculate the sequential funnel

from pyspark.sql import functions as F
from pyspark.sql.window import Window

SESSIONIZED_TABLE = (
    "ecommerce_intelligence.silver.sessionized_clickstream_events"
)

events_df = spark.table(SESSIONIZED_TABLE)

# 1. Session-presence funnel.
session_presence = (
    events_df
    .groupBy("derived_session_id")
    .agg(
        F.max(
            F.when(F.col("event_type") == "view", 1).otherwise(0)
        ).alias("has_view"),
        F.max(
            F.when(F.col("event_type") == "cart", 1).otherwise(0)
        ).alias("has_cart"),
        F.max(
            F.when(F.col("event_type") == "purchase", 1).otherwise(0)
        ).alias("has_purchase")
    )
)

print("=== SESSION-PRESENCE FUNNEL ===")
session_presence.agg(
    F.count("*").alias("all_sessions"),
    F.sum("has_view").alias("sessions_with_view"),
    F.sum("has_cart").alias("sessions_with_cart"),
    F.sum("has_purchase").alias("sessions_with_purchase")
).show(truncate=False)

# 2. Ordered progression at session level.
# First timestamp of each event type in each session.
first_event_times = (
    events_df
    .groupBy("derived_session_id")
    .agg(
        F.min(
            F.when(F.col("event_type") == "view", F.col("event_time"))
        ).alias("first_view_time"),
        F.min(
            F.when(F.col("event_type") == "cart", F.col("event_time"))
        ).alias("first_cart_time"),
        F.min(
            F.when(F.col("event_type") == "purchase", F.col("event_time"))
        ).alias("first_purchase_time")
    )
    .withColumn(
        "view_before_cart",
        F.col("first_view_time").isNotNull()
        & F.col("first_cart_time").isNotNull()
        & (F.col("first_view_time") < F.col("first_cart_time"))
    )
    .withColumn(
        "cart_before_purchase",
        F.col("first_cart_time").isNotNull()
        & F.col("first_purchase_time").isNotNull()
        & (F.col("first_cart_time") < F.col("first_purchase_time"))
    )
    .withColumn(
        "ordered_view_cart_purchase",
        F.col("view_before_cart")
        & F.col("cart_before_purchase")
        & (F.col("first_view_time") < F.col("first_purchase_time"))
    )
)

print("\n=== STRICT TIMESTAMP-ORDERED FUNNEL ===")
first_event_times.agg(
    F.count("*").alias("all_sessions"),
    F.sum(
        F.col("view_before_cart").cast("long")
    ).alias("sessions_view_then_cart"),
    F.sum(
        F.col("cart_before_purchase").cast("long")
    ).alias("sessions_cart_then_purchase"),
    F.sum(
        F.col("ordered_view_cart_purchase").cast("long")
    ).alias("sessions_view_cart_purchase_in_order")
).show(truncate=False)


# COMMAND ----------

## step-3: Validate same product progression

from pyspark.sql import functions as F

print("=== SAME-PRODUCT JOURNEY ANALYSIS ===")

# Find the first timestamp of each event type
# for each product within each behavioral session.
product_journeys = (
    events_df
    .groupBy("derived_session_id", "user_id", "product_id")
    .agg(
        F.min(
            F.when(
                F.col("event_type") == "view",
                F.col("event_time")
            )
        ).alias("first_view_time"),

        F.min(
            F.when(
                F.col("event_type") == "cart",
                F.col("event_time")
            )
        ).alias("first_cart_time"),

        F.min(
            F.when(
                F.col("event_type") == "purchase",
                F.col("event_time")
            )
        ).alias("first_purchase_time")
    )
)

# Require strictly increasing timestamps for the same product.
product_journeys = (
    product_journeys
    .withColumn(
        "same_product_view_then_cart",
        F.col("first_view_time").isNotNull()
        & F.col("first_cart_time").isNotNull()
        & (F.col("first_view_time") < F.col("first_cart_time"))
    )
    .withColumn(
        "same_product_cart_then_purchase",
        F.col("first_cart_time").isNotNull()
        & F.col("first_purchase_time").isNotNull()
        & (F.col("first_cart_time") < F.col("first_purchase_time"))
    )
    .withColumn(
        "same_product_full_journey",
        F.col("first_view_time").isNotNull()
        & F.col("first_cart_time").isNotNull()
        & F.col("first_purchase_time").isNotNull()
        & (F.col("first_view_time") < F.col("first_cart_time"))
        & (F.col("first_cart_time") < F.col("first_purchase_time"))
    )
)

print("\nProduct-level journey counts:")
product_journeys.agg(
    F.count("*").alias("session_product_pairs"),
    F.sum(
        F.col("same_product_view_then_cart").cast("long")
    ).alias("products_viewed_then_carted"),
    F.sum(
        F.col("same_product_cart_then_purchase").cast("long")
    ).alias("products_carted_then_purchased"),
    F.sum(
        F.col("same_product_full_journey").cast("long")
    ).alias("products_with_full_journey")
).show(truncate=False)

# Count sessions with at least one qualifying product journey.
same_product_session_summary = (
    product_journeys
    .groupBy("derived_session_id")
    .agg(
        F.max(
            F.col("same_product_view_then_cart").cast("int")
        ).alias("has_same_product_view_cart"),
        F.max(
            F.col("same_product_cart_then_purchase").cast("int")
        ).alias("has_same_product_cart_purchase"),
        F.max(
            F.col("same_product_full_journey").cast("int")
        ).alias("has_same_product_full_journey")
    )
)

print("\nSessions with same-product progression:")
same_product_session_summary.agg(
    F.sum("has_same_product_view_cart")
        .alias("sessions_same_product_view_cart"),
    F.sum("has_same_product_cart_purchase")
        .alias("sessions_same_product_cart_purchase"),
    F.sum("has_same_product_full_journey")
        .alias("sessions_same_product_full_journey")
).show(truncate=False)

print("\nExample complete same-product journeys:")
product_journeys.filter(
    F.col("same_product_full_journey")
).orderBy(
    F.col("first_purchase_time").desc()
).show(10, truncate=False)


# COMMAND ----------

## step-4: save the journey metrics in gold

from pyspark.sql import functions as F

FUNNEL_GOLD_TABLE = (
    "ecommerce_intelligence.gold.customer_journey_funnel"
)

# Aggregate session-presence metrics.
presence = session_presence.agg(
    F.count("*").alias("all_sessions"),
    F.sum("has_view").alias("sessions_with_view"),
    F.sum("has_cart").alias("sessions_with_cart"),
    F.sum("has_purchase").alias("sessions_with_purchase")
).first()

# Aggregate strictly timestamp-ordered session metrics.
ordered = first_event_times.agg(
    F.sum(F.col("view_before_cart").cast("long"))
        .alias("view_then_cart"),
    F.sum(F.col("cart_before_purchase").cast("long"))
        .alias("cart_then_purchase"),
    F.sum(F.col("ordered_view_cart_purchase").cast("long"))
        .alias("ordered_full_journey")
).first()

# Aggregate same-product journey metrics.
product_metrics = product_journeys.agg(
    F.count("*").alias("session_product_pairs"),
    F.sum(
        F.col("same_product_view_then_cart").cast("long")
    ).alias("product_view_then_cart"),
    F.sum(
        F.col("same_product_cart_then_purchase").cast("long")
    ).alias("product_cart_then_purchase"),
    F.sum(
        F.col("same_product_full_journey").cast("long")
    ).alias("product_full_journey")
).first()

same_product_sessions = same_product_session_summary.agg(
    F.sum("has_same_product_view_cart")
        .alias("sessions_same_product_view_cart"),
    F.sum("has_same_product_cart_purchase")
        .alias("sessions_same_product_cart_purchase"),
    F.sum("has_same_product_full_journey")
        .alias("sessions_same_product_full_journey")
).first()

all_sessions = int(presence["all_sessions"])
session_product_pairs = int(product_metrics["session_product_pairs"])

metrics = [
    ("sessions_with_view", "session", int(presence["sessions_with_view"]), all_sessions),
    ("sessions_with_cart", "session", int(presence["sessions_with_cart"]), all_sessions),
    ("sessions_with_purchase", "session", int(presence["sessions_with_purchase"]), all_sessions),

    ("sessions_view_then_cart", "session", int(ordered["view_then_cart"]), all_sessions),
    ("sessions_cart_then_purchase", "session", int(ordered["cart_then_purchase"]), all_sessions),
    ("sessions_ordered_view_cart_purchase", "session", int(ordered["ordered_full_journey"]), all_sessions),

    ("sessions_same_product_view_cart", "session", int(same_product_sessions["sessions_same_product_view_cart"]), all_sessions),
    ("sessions_same_product_cart_purchase", "session", int(same_product_sessions["sessions_same_product_cart_purchase"]), all_sessions),
    ("sessions_same_product_full_journey", "session", int(same_product_sessions["sessions_same_product_full_journey"]), all_sessions),

    ("product_pairs_view_then_cart", "session_product_pair", int(product_metrics["product_view_then_cart"]), session_product_pairs),
    ("product_pairs_cart_then_purchase", "session_product_pair", int(product_metrics["product_cart_then_purchase"]), session_product_pairs),
    ("product_pairs_full_journey", "session_product_pair", int(product_metrics["product_full_journey"]), session_product_pairs)
]

metrics_df = spark.createDataFrame(
    metrics,
    [
        "metric_name",
        "entity_level",
        "metric_count",
        "denominator_count"
    ]
).withColumn(
    "rate",
    F.col("metric_count") / F.col("denominator_count")
).withColumn(
    "calculated_at",
    F.current_timestamp()
)

(
    metrics_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(FUNNEL_GOLD_TABLE)
)

print("Saved:", FUNNEL_GOLD_TABLE)

metrics_df.orderBy("entity_level", "metric_name").show(
    30,
    truncate=False
)


# COMMAND ----------

## step-5: verify the persisted table

funnel_check = spark.table(
    "ecommerce_intelligence.gold.customer_journey_funnel"
)

print("=== GOLD JOURNEY METRICS VERIFICATION ===")
print("Metric rows:", funnel_check.count())

funnel_check.select(
    "metric_name",
    "entity_level",
    "metric_count",
    "denominator_count",
    F.round(F.col("rate") * 100, 3).alias("rate_percent")
).orderBy(
    "entity_level",
    "metric_name"
).show(30, truncate=False)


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

