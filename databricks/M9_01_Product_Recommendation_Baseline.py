# Databricks notebook source
##We'll first inspect the existing sessionized clickstream table so the recommendation pipeline uses the actual column names and schema.


from pyspark.sql import functions as F

EVENTS_TABLE = "ecommerce_intelligence.silver.sessionized_clickstream_events"
SESSIONS_TABLE = "ecommerce_intelligence.gold.customer_sessions"

events_df = spark.table(EVENTS_TABLE)

print("=== SESSIONIZED CLICKSTREAM SCHEMA ===")
events_df.printSchema()

print("=== TOTAL EVENTS ===")
print(events_df.count())

print("=== EVENT TYPE DISTRIBUTION ===")
(
    events_df
    .groupBy("event_type")
    .agg(F.count("*").alias("event_count"))
    .orderBy(F.desc("event_count"))
    .show(truncate=False)
)

print("=== SAMPLE EVENTS ===")
events_df.select(
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "user_id",
    "user_session"
).show(10, truncate=False)


# COMMAND ----------

## 2. analyze recommendation interaction

from pyspark.sql import functions as F

# Retain usable interactions for recommendation analysis.
interactions_df = (
    events_df
    .filter(
        F.col("user_id").isNotNull()
        & F.col("product_id").isNotNull()
        & F.col("derived_session_id").isNotNull()
        & F.col("event_time").isNotNull()
        & F.col("event_type").isin("view", "cart", "purchase")
    )
    .select(
        "user_id",
        "derived_session_id",
        "event_time",
        "event_type",
        "product_id",
        "category_id",
        "price"
    )
)

print("=== USABLE INTERACTIONS ===")
print("Total interactions:", interactions_df.count())

print("=== INTERACTION TYPES ===")
(
    interactions_df
    .groupBy("event_type")
    .agg(
        F.count("*").alias("events"),
        F.countDistinct("product_id").alias("distinct_products"),
        F.countDistinct("user_id").alias("distinct_users")
    )
    .orderBy("event_type")
    .show(truncate=False)
)

# Count distinct products explored within each derived session.
session_product_counts = (
    interactions_df
    .groupBy("derived_session_id")
    .agg(
        F.countDistinct("product_id").alias("distinct_products"),
        F.countDistinct("user_id").alias("distinct_users"),
        F.count("*").alias("interaction_events")
    )
)

print("=== SESSION PRODUCT DIVERSITY ===")
session_product_counts.select(
    F.count("*").alias("sessions"),
    F.avg("distinct_products").alias("avg_distinct_products"),
    F.expr("percentile_approx(distinct_products, 0.50)").alias("median_distinct_products"),
    F.expr("percentile_approx(distinct_products, 0.90)").alias("p90_distinct_products"),
    F.max("distinct_products").alias("max_distinct_products")
).show(truncate=False)

print("=== SESSION IDENTITY CHECK ===")
session_product_counts.groupBy("distinct_users").count().orderBy(
    "distinct_users"
).show(truncate=False)


# COMMAND ----------

## 3. Build product co-occurence baseline

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Use product views as the baseline signal.
# One row per derived session and product.
session_product_views = (
    interactions_df
    .filter(F.col("event_type") == "view")
    .groupBy("derived_session_id", "product_id")
    .agg(
        F.min("event_time").alias("first_view_time"),
        F.first("user_id").alias("user_id")
    )
)

# Keep sessions with a manageable number of products.
# Retain the first 20 distinct products by first-view time.
session_product_window = Window.partitionBy(
    "derived_session_id"
).orderBy(
    F.col("first_view_time").asc(),
    F.col("product_id").asc()
)

session_product_views_capped = (
    session_product_views
    .withColumn(
        "product_rank",
        F.row_number().over(session_product_window)
    )
    .filter(F.col("product_rank") <= 20)
    .drop("product_rank")
)

print("=== VIEW SESSION-PRODUCT DATA ===")
print("Distinct session-product interactions:", session_product_views.count())
print("After 20-product cap:", session_product_views_capped.count())

print("=== SESSION CAP IMPACT ===")
print(
    "Sessions exceeding 20 distinct viewed products:",
    session_product_views
    .groupBy("derived_session_id")
    .agg(F.count("*").alias("product_count"))
    .filter(F.col("product_count") > 20)
    .count()
)

print("=== CAPPED SESSION DISTRIBUTION ===")
(
    session_product_views_capped
    .groupBy("derived_session_id")
    .agg(F.count("*").alias("products"))
    .select(
        F.count("*").alias("sessions"),
        F.max("products").alias("max_products_per_session"),
        F.avg("products").alias("avg_products_per_session")
    )
    .show(truncate=False)
)


# COMMAND ----------

## 4. generate product co-occurence pairs

from pyspark.sql import functions as F

# Self-join products within each session to generate unordered pairs.
left = session_product_views_capped.alias("a")
right = session_product_views_capped.alias("b")

session_product_pairs = (
    left.join(
        right,
        (F.col("a.derived_session_id") == F.col("b.derived_session_id"))
        & (F.col("a.product_id") < F.col("b.product_id")),
        "inner"
    )
    .select(
        F.col("a.product_id").alias("product_a"),
        F.col("b.product_id").alias("product_b"),
        F.col("a.derived_session_id").alias("derived_session_id")
    )
)

print("=== GENERATED SESSION PRODUCT PAIRS ===")
print("Pair rows:", session_product_pairs.count())

# Count the number of sessions supporting each product pair.
product_cooccurrence = (
    session_product_pairs
    .groupBy("product_a", "product_b")
    .agg(
        F.countDistinct("derived_session_id").alias("cooccurrence_sessions")
    )
    .filter(F.col("cooccurrence_sessions") >= 3)
)

print("=== FILTERED PRODUCT CO-OCCURRENCE ===")
print("Pairs supported by at least 3 sessions:", product_cooccurrence.count())

product_cooccurrence.orderBy(
    F.desc("cooccurrence_sessions")
).show(10, truncate=False)


# COMMAND ----------

## 5. build ranked, bidirectional recommendations

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Convert each unordered pair into two recommendation directions.
recommendations_ab = product_cooccurrence.select(
    F.col("product_a").alias("source_product_id"),
    F.col("product_b").alias("recommended_product_id"),
    F.col("cooccurrence_sessions")
)

recommendations_ba = product_cooccurrence.select(
    F.col("product_b").alias("source_product_id"),
    F.col("product_a").alias("recommended_product_id"),
    F.col("cooccurrence_sessions")
)

directed_recommendations = recommendations_ab.unionByName(
    recommendations_ba
)

# Rank candidates by raw co-occurrence support.
recommendation_window = Window.partitionBy(
    "source_product_id"
).orderBy(
    F.desc("cooccurrence_sessions"),
    F.asc("recommended_product_id")
)

top_product_recommendations = (
    directed_recommendations
    .withColumn(
        "recommendation_rank",
        F.row_number().over(recommendation_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
)

print("=== TOP-10 RECOMMENDATION TABLE ===")
print("Recommendation rows:", top_product_recommendations.count())

print("=== PRODUCTS WITH RECOMMENDATIONS ===")
print(
    top_product_recommendations
    .select("source_product_id")
    .distinct()
    .count()
)

print("=== EXAMPLE RECOMMENDATIONS ===")
(
    top_product_recommendations
    .filter(F.col("source_product_id") == 1004767)
    .orderBy("recommendation_rank")
    .show(truncate=False)
)


# COMMAND ----------

## persist recommendations to the gold layer.

RECOMMENDATIONS_TABLE = (
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations"
)

# Persist the top-10 co-occurrence recommendations.
(
    top_product_recommendations
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(RECOMMENDATIONS_TABLE)
)

print("Saved recommendation table:", RECOMMENDATIONS_TABLE)

# Verify the persisted table.
saved_recommendations = spark.table(RECOMMENDATIONS_TABLE)

print("Persisted recommendation rows:", saved_recommendations.count())

print(
    "Distinct source products:",
    saved_recommendations.select("source_product_id").distinct().count()
)

print("=== SAVED TABLE SAMPLE ===")
(
    saved_recommendations
    .filter(F.col("source_product_id") == 1004767)
    .orderBy("recommendation_rank")
    .show(10, truncate=False)
)


# COMMAND ----------

## 7. Build a popularity baseline

from pyspark.sql import functions as F
from pyspark.sql.window import Window

POPULARITY_TABLE = (
    "ecommerce_intelligence.gold.product_popularity_recommendations"
)

# Count historical purchase events per product.
product_purchase_popularity = (
    interactions_df
    .filter(F.col("event_type") == "purchase")
    .groupBy("product_id")
    .agg(
        F.count("*").alias("purchase_events"),
        F.countDistinct("user_id").alias("purchasing_users")
    )
)

# Rank products by purchase-event count.
popularity_window = Window.orderBy(
    F.desc("purchase_events"),
    F.asc("product_id")
)

top_popular_products = (
    product_purchase_popularity
    .withColumn(
        "popularity_rank",
        F.row_number().over(popularity_window)
    )
    .filter(F.col("popularity_rank") <= 100)
)

# Persist the top 100 popular products.
(
    top_popular_products
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(POPULARITY_TABLE)
)

saved_popularity = spark.table(POPULARITY_TABLE)

print("Saved popularity table:", POPULARITY_TABLE)
print("Persisted rows:", saved_popularity.count())

print("=== TOP 20 PRODUCTS BY PURCHASE EVENTS ===")
(
    saved_popularity
    .filter(F.col("popularity_rank") <= 20)
    .orderBy("popularity_rank")
    .show(20, truncate=False)
)


# COMMAND ----------

## 8. Time aware evaluation

from pyspark.sql import functions as F

TRAIN_END = "2019-10-25"

# Create time-aware training and test interactions.
train_events = interactions_df.filter(
    F.col("event_time") < F.to_timestamp(F.lit(TRAIN_END))
)

test_events = interactions_df.filter(
    F.col("event_time") >= F.to_timestamp(F.lit(TRAIN_END))
)

print("=== TIME-AWARE SPLIT ===")
print("Training events:", train_events.count())
print("Test events:", test_events.count())

print("=== TRAIN EVENT TYPES ===")
(
    train_events.groupBy("event_type")
    .count()
    .orderBy("event_type")
    .show()
)

print("=== TEST EVENT TYPES ===")
(
    test_events.groupBy("event_type")
    .count()
    .orderBy("event_type")
    .show()
)

print("=== TEST PURCHASE COVERAGE ===")
test_purchases = (
    test_events
    .filter(F.col("event_type") == "purchase")
    .select("user_id", "product_id", "event_time")
    .dropDuplicates(["user_id", "product_id"])
)

print("Distinct user-product purchase targets:", test_purchases.count())
print("Distinct test purchasers:", test_purchases.select("user_id").distinct().count())
print("Distinct test purchased products:", test_purchases.select("product_id").distinct().count())


# COMMAND ----------

## 9. Build training only co-occurence recommendations

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Build unique session-product views from training data only.
train_session_product_views = (
    train_events
    .filter(F.col("event_type") == "view")
    .groupBy("derived_session_id", "product_id")
    .agg(F.min("event_time").alias("first_view_time"))
)

# Apply the same 20-product cap used by the initial baseline.
train_session_window = Window.partitionBy(
    "derived_session_id"
).orderBy(
    F.col("first_view_time").asc(),
    F.col("product_id").asc()
)

train_session_product_capped = (
    train_session_product_views
    .withColumn("product_rank", F.row_number().over(train_session_window))
    .filter(F.col("product_rank") <= 20)
    .drop("product_rank")
)

# Generate unordered pairs within each training session.
a = train_session_product_capped.alias("a")
b = train_session_product_capped.alias("b")

train_pairs = (
    a.join(
        b,
        (F.col("a.derived_session_id") == F.col("b.derived_session_id"))
        & (F.col("a.product_id") < F.col("b.product_id")),
        "inner"
    )
    .select(
        F.col("a.product_id").alias("product_a"),
        F.col("b.product_id").alias("product_b"),
        F.col("a.derived_session_id").alias("derived_session_id")
    )
)

# Count distinct supporting sessions and apply minimum support.
train_cooccurrence = (
    train_pairs
    .groupBy("product_a", "product_b")
    .agg(
        F.countDistinct("derived_session_id").alias("cooccurrence_sessions")
    )
    .filter(F.col("cooccurrence_sessions") >= 3)
)

# Turn unordered pairs into bidirectional recommendations.
train_directed_recommendations = (
    train_cooccurrence.select(
        F.col("product_a").alias("source_product_id"),
        F.col("product_b").alias("recommended_product_id"),
        "cooccurrence_sessions"
    )
    .unionByName(
        train_cooccurrence.select(
            F.col("product_b").alias("source_product_id"),
            F.col("product_a").alias("recommended_product_id"),
            "cooccurrence_sessions"
        )
    )
)

# Rank top 10 candidates for each source product.
train_rec_window = Window.partitionBy(
    "source_product_id"
).orderBy(
    F.desc("cooccurrence_sessions"),
    F.asc("recommended_product_id")
)

train_top_recommendations = (
    train_directed_recommendations
    .withColumn(
        "recommendation_rank",
        F.row_number().over(train_rec_window)
    )
    .filter(F.col("recommendation_rank") <= 10)
)

print("Training session-product rows:", train_session_product_capped.count())
print("Training co-occurrence pairs:", train_cooccurrence.count())
print("Training recommendation rows:", train_top_recommendations.count())
print(
    "Training source products:",
    train_top_recommendations.select("source_product_id").distinct().count()
)


# COMMAND ----------

## 10. Build training only purchase popularity

from pyspark.sql import functions as F
from pyspark.sql.window import Window

TRAIN_POPULARITY_TABLE = (
    "ecommerce_intelligence.gold.product_popularity_train_oct2019"
)

# Count training-period purchases per product.
train_product_popularity = (
    train_events
    .filter(F.col("event_type") == "purchase")
    .groupBy("product_id")
    .agg(
        F.count("*").alias("purchase_events"),
        F.countDistinct("user_id").alias("purchasing_users")
    )
)

# Select the top 100 products using deterministic ranking.
popularity_window = Window.orderBy(
    F.desc("purchase_events"),
    F.asc("product_id")
)

train_top_popular_products = (
    train_product_popularity
    .withColumn(
        "popularity_rank",
        F.row_number().over(popularity_window)
    )
    .filter(F.col("popularity_rank") <= 100)
)

# Persist the training-only popularity baseline.
(
    train_top_popular_products
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TRAIN_POPULARITY_TABLE)
)

saved_train_popularity = spark.table(TRAIN_POPULARITY_TABLE)

print("=== TRAINING POPULARITY BASELINE ===")
print("Persisted rows:", saved_train_popularity.count())

saved_train_popularity.orderBy("popularity_rank").show(10, truncate=False)


# COMMAND ----------

## 11. Evaluate Recall@10 and catalog coverage

from pyspark.sql import functions as F

K = 10

# Held-out purchase targets: distinct user-product pairs.
test_purchase_targets = (
    test_events
    .filter(F.col("event_type") == "purchase")
    .select("user_id", F.col("product_id").alias("target_product_id"))
    .dropDuplicates(["user_id", "target_product_id"])
)

# Products viewed by each user during the test period.
test_user_views = (
    test_events
    .filter(F.col("event_type") == "view")
    .select("user_id", F.col("product_id").alias("source_product_id"))
    .dropDuplicates(["user_id", "source_product_id"])
)

# Co-occurrence candidates from training-only recommendations.
cooccurrence_candidates = (
    test_user_views
    .join(
        train_top_recommendations.select(
            "source_product_id",
            "recommended_product_id",
            "recommendation_rank"
        ),
        on="source_product_id",
        how="inner"
    )
    .select(
        "user_id",
        F.col("recommended_product_id").alias("recommended_product_id")
    )
    .dropDuplicates(["user_id", "recommended_product_id"])
)

# Keep only users for whom the model generated at least one candidate.
cooccurrence_user_candidates = (
    cooccurrence_candidates
    .groupBy("user_id")
    .agg(
        F.collect_set("recommended_product_id").alias("candidate_products")
    )
)

cooccurrence_user_targets = (
    test_purchase_targets
    .groupBy("user_id")
    .agg(
        F.collect_set("target_product_id").alias("target_products")
    )
)

cooccurrence_eval = (
    cooccurrence_user_targets
    .join(cooccurrence_user_candidates, on="user_id", how="inner")
    .withColumn(
        "hits",
        F.size(F.array_intersect("target_products", "candidate_products"))
    )
    .withColumn(
        "recall_at_10",
        F.col("hits") / F.size("target_products")
    )
)

print("=== CO-OCCURRENCE EVALUATION ===")
cooccurrence_eval.agg(
    F.count("*").alias("users_evaluated"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)

print(
    "Distinct recommended catalog products:",
    cooccurrence_candidates.select("recommended_product_id").distinct().count()
)

# Evaluate the top-10 popularity list against the same purchase targets.
popular_product_ids = [
    row["product_id"]
    for row in saved_train_popularity
        .filter(F.col("popularity_rank") <= K)
        .select("product_id")
        .collect()
]

popular_array = F.array(
    *[F.lit(product_id).cast("long") for product_id in popular_product_ids]
)

popularity_eval = (
    cooccurrence_user_targets
    .withColumn("candidate_products", popular_array)
    .withColumn(
        "hits",
        F.size(F.array_intersect("target_products", "candidate_products"))
    )
    .withColumn(
        "recall_at_10",
        F.col("hits") / F.size("target_products")
    )
)

print("=== POPULARITY EVALUATION ===")
popularity_eval.agg(
    F.count("*").alias("users_evaluated"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)


# COMMAND ----------

## 12. Correct the offline eval. --> It reuses the training-only co-occurrence recommendations and popularity table.

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Define a strictly ordered context and target window.
context_views = (
    interactions_df
    .filter(
        (F.col("event_type") == "view")
        & (F.col("event_time") >= F.to_timestamp(F.lit("2019-10-25")))
        & (F.col("event_time") < F.to_timestamp(F.lit("2019-10-29")))
    )
    .select(
        "user_id",
        F.col("product_id").alias("source_product_id")
    )
    .dropDuplicates(["user_id", "source_product_id"])
)

target_purchases = (
    interactions_df
    .filter(
        (F.col("event_type") == "purchase")
        & (F.col("event_time") >= F.to_timestamp(F.lit("2019-10-29")))
        & (F.col("event_time") < F.to_timestamp(F.lit("2019-11-01")))
    )
    .select(
        "user_id",
        F.col("product_id").alias("target_product_id")
    )
    .dropDuplicates(["user_id", "target_product_id"])
)

# Keep users with both earlier context and later purchase targets.
target_users = target_purchases.select("user_id").distinct()
context_users = context_views.select("user_id").distinct()

eligible_users = target_users.join(
    context_users,
    on="user_id",
    how="inner"
)

eligible_targets = target_purchases.join(
    eligible_users,
    on="user_id",
    how="inner"
)

eligible_context = context_views.join(
    eligible_users,
    on="user_id",
    how="inner"
)

print("=== TEMPORAL EVALUATION COHORT ===")
print("Context users:", context_users.count())
print("Users with later purchases:", target_users.count())
print("Eligible users:", eligible_users.count())
print("Distinct purchase targets:", eligible_targets.count())

# Generate candidates from the training-only co-occurrence model.
candidate_scores = (
    eligible_context
    .join(
        train_top_recommendations.select(
            "source_product_id",
            "recommended_product_id",
            "cooccurrence_sessions"
        ),
        on="source_product_id",
        how="inner"
    )
    .groupBy("user_id", "recommended_product_id")
    .agg(
        F.sum("cooccurrence_sessions").alias("recommendation_score")
    )
)

# Rank each user's candidates and retain exactly the top 10 when available.
user_rank_window = Window.partitionBy("user_id").orderBy(
    F.desc("recommendation_score"),
    F.asc("recommended_product_id")
)

cooccurrence_top10 = (
    candidate_scores
    .withColumn("rank", F.row_number().over(user_rank_window))
    .filter(F.col("rank") <= 10)
    .select(
        "user_id",
        F.col("recommended_product_id").alias("target_product_id")
    )
)

# Popularity recommends the same training-only top 10 products to everyone.
popular_top10 = (
    saved_train_popularity
    .filter(F.col("popularity_rank") <= 10)
    .select(F.col("product_id").alias("target_product_id"))
)

popularity_top10_per_user = eligible_users.crossJoin(popular_top10)

# Calculate user-level recall using the same eligible cohort.
target_counts = eligible_targets.groupBy("user_id").agg(
    F.countDistinct("target_product_id").alias("target_count")
)

def evaluate_recall_at_10(recommendations, targets, label):
    hits = (
        recommendations
        .join(
            targets,
            on=["user_id", "target_product_id"],
            how="inner"
        )
        .groupBy("user_id")
        .agg(F.countDistinct("target_product_id").alias("hits"))
    )

    per_user = (
        target_counts
        .join(hits, on="user_id", how="left")
        .fillna({"hits": 0})
        .withColumn("recall_at_10", F.col("hits") / F.col("target_count"))
    )

    print(f"=== {label} ===")
    per_user.agg(
        F.count("*").alias("eligible_users"),
        F.avg("recall_at_10").alias("mean_user_recall_at_10"),
        F.sum("hits").alias("total_hits")
    ).show(truncate=False)

    print(
        "Catalog coverage:",
        recommendations.select("target_product_id").distinct().count()
    )

    return per_user

cooccurrence_eval_v2 = evaluate_recall_at_10(
    cooccurrence_top10,
    eligible_targets,
    "CO-OCCURRENCE TOP-10"
)

popularity_eval_v2 = evaluate_recall_at_10(
    popularity_top10_per_user,
    eligible_targets,
    "POPULARITY TOP-10"
)


# COMMAND ----------

## 13. Check recommendation-list quality --> Before persisting the final evaluation, let's verify whether the co-occurrence model actually produces 10 recommendations for each eligible user. Some users may have fewer than 10 candidates, which affects how we interpret Recall@10.


from pyspark.sql import functions as F

# Count recommendations per eligible user.
cooccurrence_list_sizes = (
    cooccurrence_top10
    .groupBy("user_id")
    .agg(
        F.countDistinct("target_product_id").alias("recommendation_count")
    )
)

eligible_user_count = eligible_users.count()

print("=== RECOMMENDATION LIST SIZE ===")
cooccurrence_list_sizes.agg(
    F.count("*").alias("users_with_recommendations"),
    F.avg("recommendation_count").alias("avg_recommendations"),
    F.min("recommendation_count").alias("minimum_recommendations"),
    F.max("recommendation_count").alias("maximum_recommendations")
).show(truncate=False)

print("Eligible users:", eligible_user_count)

print("=== RECOMMENDATION COUNT DISTRIBUTION ===")
(
    cooccurrence_list_sizes
    .groupBy("recommendation_count")
    .count()
    .orderBy("recommendation_count")
    .show(20, truncate=False)
)

# Calculate hit rate: fraction of eligible users with at least one hit.
cooccurrence_eval_v2.agg(
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10")
).show(truncate=False)

popularity_eval_v2.agg(
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10")
).show(truncate=False)


# COMMAND ----------

## persist the evaluation artifacts

from pyspark.sql import functions as F

EVALUATION_TABLE = (
    "ecommerce_intelligence.gold.recommendation_baseline_evaluation"
)

# Create a compact evaluation summary with model-level metrics.
cooccurrence_summary = cooccurrence_eval_v2.agg(
    F.count("*").alias("eligible_users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
).withColumn("model_name", F.lit("session_cooccurrence"))

popularity_summary = popularity_eval_v2.agg(
    F.count("*").alias("eligible_users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
).withColumn("model_name", F.lit("purchase_popularity"))

evaluation_summary = (
    cooccurrence_summary
    .unionByName(popularity_summary)
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
)

(
    evaluation_summary
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(EVALUATION_TABLE)
)

print("Saved:", EVALUATION_TABLE)
spark.table(EVALUATION_TABLE).show(truncate=False)


# COMMAND ----------

## persist user level evaluation model

# Persist per-user evaluation metrics for reproducibility.

USER_EVALUATION_TABLE = (
    "ecommerce_intelligence.gold.recommendation_baseline_user_evaluation"
)

cooccurrence_user_metrics = (
    cooccurrence_eval_v2
    .select(
        "user_id",
        "target_count",
        "hits",
        "recall_at_10"
    )
    .withColumn("model_name", F.lit("session_cooccurrence"))
)

popularity_user_metrics = (
    popularity_eval_v2
    .select(
        "user_id",
        "target_count",
        "hits",
        "recall_at_10"
    )
    .withColumn("model_name", F.lit("purchase_popularity"))
)

user_evaluation_results = (
    cooccurrence_user_metrics
    .unionByName(popularity_user_metrics)
    .withColumn("k", F.lit(10))
    .withColumn("context_start", F.lit("2019-10-25"))
    .withColumn("context_end_exclusive", F.lit("2019-10-29"))
    .withColumn("target_start", F.lit("2019-10-29"))
    .withColumn("target_end_exclusive", F.lit("2019-11-01"))
)

(
    user_evaluation_results
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(USER_EVALUATION_TABLE)
)

saved_user_evaluation = spark.table(USER_EVALUATION_TABLE)

print("Saved:", USER_EVALUATION_TABLE)
print("Persisted rows:", saved_user_evaluation.count())

saved_user_evaluation.groupBy("model_name").agg(
    F.count("*").alias("users"),
    F.avg("recall_at_10").alias("mean_user_recall_at_10"),
    F.avg(
        F.when(F.col("hits") > 0, 1.0).otherwise(0.0)
    ).alias("hit_rate_at_10"),
    F.sum("hits").alias("total_hits")
).show(truncate=False)


# COMMAND ----------

## check the training specefic table creation
from pyspark.sql import functions as F

TRAIN_COOC_TABLE = (
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019"
)

print("=== TRAINING CO-OCCURRENCE TABLE SCHEMA ===")
spark.table(TRAIN_COOC_TABLE).printSchema()

print("=== TABLE ROW COUNT ===")
print(spark.table(TRAIN_COOC_TABLE).count())

print("=== DELTA HISTORY ===")
(
    spark.sql(f"DESCRIBE HISTORY {TRAIN_COOC_TABLE}")
    .select("version", "timestamp", "operation", "operationParameters")
    .show(20, truncate=False)
)

# COMMAND ----------

## verify the table against the full-period baseline

from pyspark.sql import functions as F

TRAIN_TABLE = (
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations_train_oct2019"
)
FULL_TABLE = (
    "ecommerce_intelligence.gold.product_cooccurrence_recommendations"
)

train_rec = spark.table(TRAIN_TABLE)
full_rec = spark.table(FULL_TABLE)

# Compare the recommendation rows in both tables.
train_only = train_rec.exceptAll(full_rec)
full_only = full_rec.exceptAll(train_rec)

print("=== TABLE COMPARISON ===")
print("Training-table rows:", train_rec.count())
print("Full-period-table rows:", full_rec.count())
print("Rows only in training table:", train_only.count())
print("Rows only in full-period table:", full_only.count())

print("=== SAMPLE TRAINING RECOMMENDATIONS ===")
train_rec.orderBy(
    "source_product_id", "recommendation_rank"
).show(10, truncate=False)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

