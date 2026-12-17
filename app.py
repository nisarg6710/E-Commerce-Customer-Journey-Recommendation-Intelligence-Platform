import os

import logging

import pandas as pd
import plotly.express as px
import streamlit as st
from databricks import sql
from dotenv import load_dotenv

load_dotenv()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("ecommerce_dashboard")

# Reduce verbose Databricks connector logs
logging.getLogger("databricks").setLevel(logging.WARNING)

st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("E-Commerce Customer Journey & Recommendation Intelligence")
st.caption(
    "Executive Overview | October 2019 clickstream analytics"
)


st.caption(
    "The selected date range applies to Executive Overview "
    "and Customer Journey & Funnel analytics. Recommendation "
    "performance uses a fixed offline evaluation period: "
    "browsing context from October 25–28, 2019, and purchase "
    "targets from October 29–31, 2019."
)



## diagnostic part ->can uncomment and use when reqd
# print("=== DATABRICKS CONFIG CHECK ===")

# print(
#     "Hostname loaded:",
#     bool(os.getenv("DATABRICKS_SERVER_HOSTNAME"))
# )

# print(
#     "HTTP Path loaded:",
#     bool(os.getenv("DATABRICKS_HTTP_PATH"))
# )

# print(
#     "Token loaded:",
#     bool(os.getenv("DATABRICKS_TOKEN"))
# )

# print(
#     "Token length:",
#     len(os.getenv("DATABRICKS_TOKEN", ""))
# )
##


def get_connection():
    hostname = os.getenv("DATABRICKS_SERVER_HOSTNAME")
    http_path = os.getenv("DATABRICKS_HTTP_PATH")
    token = os.getenv("DATABRICKS_TOKEN")

    if not all([hostname, http_path, token]):
        raise ValueError(
            "Missing Databricks configuration. "
            "Check your .env file."
        )

    return sql.connect(
        server_hostname=hostname,
        http_path=http_path,
        access_token=token,
    )



@st.cache_data(ttl=300)
def load_daily_performance():
    query = """
        SELECT
            event_date,
            total_events,
            active_users,
            source_sessions,
            views,
            carts,
            purchases
        FROM ecommerce_intelligence.gold.daily_performance
        ORDER BY event_date
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)



@st.cache_data(ttl=300)
def load_customer_journey_funnel(start_date, end_date):
    start_date_sql = start_date.strftime("%Y-%m-%d")
    end_date_sql = end_date.strftime("%Y-%m-%d")

    query = f"""
        WITH filtered_events AS (
            SELECT
                derived_session_id,
                user_id,
                product_id,
                event_type,
                event_time
            FROM ecommerce_intelligence.silver.sessionized_clickstream_events
            WHERE event_time >= TIMESTAMP '{start_date_sql} 00:00:00'
              AND event_time < TIMESTAMP '{end_date_sql} 00:00:00'
                    + INTERVAL 1 DAY
              AND derived_session_id IS NOT NULL
        ),

        session_base AS (
            SELECT
                derived_session_id,
                MIN(CASE WHEN event_type = 'view'
                    THEN event_time END) AS first_view_time,
                MIN(CASE WHEN event_type = 'cart'
                    THEN event_time END) AS first_cart_time,
                MIN(CASE WHEN event_type = 'purchase'
                    THEN event_time END) AS first_purchase_time,
                MAX(CASE WHEN event_type = 'view'
                    THEN 1 ELSE 0 END) AS has_view,
                MAX(CASE WHEN event_type = 'cart'
                    THEN 1 ELSE 0 END) AS has_cart,
                MAX(CASE WHEN event_type = 'purchase'
                    THEN 1 ELSE 0 END) AS has_purchase
            FROM filtered_events
            GROUP BY derived_session_id
        ),

        session_view AS (
            SELECT
                derived_session_id,
                MIN(event_time) AS first_view_time
            FROM filtered_events
            WHERE event_type = 'view'
            GROUP BY derived_session_id
        ),

        session_cart_after_view AS (
            SELECT
                e.derived_session_id,
                MIN(e.event_time) AS first_cart_after_view
            FROM filtered_events e
            INNER JOIN session_view v
                ON e.derived_session_id = v.derived_session_id
            WHERE e.event_type = 'cart'
            AND e.event_time > v.first_view_time
            GROUP BY e.derived_session_id
        ),

        session_purchase_after_cart AS (
            SELECT
                e.derived_session_id
            FROM filtered_events e
            INNER JOIN session_cart_after_view c
                ON e.derived_session_id = c.derived_session_id
            WHERE e.event_type = 'purchase'
            AND e.event_time > c.first_cart_after_view
            GROUP BY e.derived_session_id
        ),

        session_flags AS (
            SELECT
                b.*,

                CASE
                    WHEN c.derived_session_id IS NOT NULL
                    THEN 1 ELSE 0
                END AS view_then_cart,

                CASE
                    WHEN b.first_cart_time < b.first_purchase_time
                    AND b.first_cart_time IS NOT NULL
                    AND b.first_purchase_time IS NOT NULL
                    THEN 1 ELSE 0
                END AS cart_then_purchase,

                CASE
                    WHEN p.derived_session_id IS NOT NULL
                    THEN 1 ELSE 0
                END AS ordered_full_journey

            FROM session_base b

            LEFT JOIN session_cart_after_view c
                ON b.derived_session_id = c.derived_session_id

            LEFT JOIN session_purchase_after_cart p
                ON b.derived_session_id = p.derived_session_id
        ),



        product_base AS (
            SELECT
                derived_session_id,
                product_id,
                MIN(CASE WHEN event_type = 'view'
                    THEN event_time END) AS first_view_time,
                MIN(CASE WHEN event_type = 'cart'
                    THEN event_time END) AS first_cart_time,
                MIN(CASE WHEN event_type = 'purchase'
                    THEN event_time END) AS first_purchase_time
            FROM filtered_events
            WHERE product_id IS NOT NULL
            GROUP BY derived_session_id, product_id
        ),

        product_flags AS (
            SELECT *,
                CASE WHEN first_view_time < first_cart_time
                    AND first_view_time IS NOT NULL
                    AND first_cart_time IS NOT NULL
                    THEN 1 ELSE 0 END AS view_then_cart,

                CASE WHEN first_cart_time < first_purchase_time
                    AND first_cart_time IS NOT NULL
                    AND first_purchase_time IS NOT NULL
                    THEN 1 ELSE 0 END AS cart_then_purchase,

                CASE WHEN first_view_time < first_cart_time
                    AND first_cart_time < first_purchase_time
                    AND first_view_time IS NOT NULL
                    AND first_cart_time IS NOT NULL
                    AND first_purchase_time IS NOT NULL
                    THEN 1 ELSE 0 END AS full_journey
            FROM product_base
        ),

        same_product_sessions AS (
            SELECT
                derived_session_id,
                MAX(view_then_cart) AS has_view_cart,
                MAX(cart_then_purchase) AS has_cart_purchase,
                MAX(full_journey) AS has_full_journey
            FROM product_flags
            GROUP BY derived_session_id
        ),

        session_totals AS (
            SELECT
                COUNT(*) AS total_sessions,
                SUM(has_view) AS sessions_with_view,
                SUM(has_cart) AS sessions_with_cart,
                SUM(has_purchase) AS sessions_with_purchase,
                SUM(view_then_cart) AS sessions_view_then_cart,
                SUM(cart_then_purchase) AS sessions_cart_then_purchase,
                SUM(ordered_full_journey) AS sessions_ordered_full,
                SUM(COALESCE(s.has_view_cart, 0)) AS same_product_view_cart,
                SUM(COALESCE(s.has_cart_purchase, 0)) AS same_product_cart_purchase,
                SUM(COALESCE(s.has_full_journey, 0)) AS same_product_full
            FROM session_flags f
            LEFT JOIN same_product_sessions s
                ON f.derived_session_id = s.derived_session_id
        ),

        pair_totals AS (
            SELECT
                COUNT(*) AS total_pairs,
                SUM(view_then_cart) AS pairs_view_cart,
                SUM(cart_then_purchase) AS pairs_cart_purchase,
                SUM(full_journey) AS pairs_full
            FROM product_flags
        ),

        metrics AS (
            SELECT 'sessions_with_view' AS metric_name,
                   'session' AS entity_level,
                   sessions_with_view AS metric_count,
                   total_sessions AS denominator_count
            FROM session_totals

            UNION ALL
            SELECT 'sessions_with_cart', 'session',
                   sessions_with_cart, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_with_purchase', 'session',
                   sessions_with_purchase, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_view_then_cart', 'session',
                   sessions_view_then_cart, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_cart_then_purchase', 'session',
                   sessions_cart_then_purchase, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_ordered_view_cart_purchase', 'session',
                   sessions_ordered_full, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_same_product_view_cart', 'session',
                   same_product_view_cart, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_same_product_cart_purchase', 'session',
                   same_product_cart_purchase, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'sessions_same_product_full_journey', 'session',
                   same_product_full, total_sessions
            FROM session_totals

            UNION ALL
            SELECT 'product_pairs_view_then_cart',
                   'session_product_pair',
                   pairs_view_cart, total_pairs
            FROM pair_totals

            UNION ALL
            SELECT 'product_pairs_cart_then_purchase',
                   'session_product_pair',
                   pairs_cart_purchase, total_pairs
            FROM pair_totals

            UNION ALL
            SELECT 'product_pairs_full_journey',
                   'session_product_pair',
                   pairs_full, total_pairs
            FROM pair_totals
        )

        SELECT
            metric_name,
            entity_level,
            metric_count,
            denominator_count,
            CASE
                WHEN denominator_count > 0
                THEN metric_count / denominator_count
                ELSE 0
            END AS rate,
            CURRENT_TIMESTAMP() AS calculated_at
        FROM metrics
        ORDER BY entity_level, metric_name
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)



@st.cache_data(ttl=300)
def load_customer_journey_funnel_by_date(start_date, end_date):
    query = """
        WITH filtered_events AS (
            SELECT
                derived_session_id,
                user_id,
                product_id,
                event_type,
                event_time
            FROM ecommerce_intelligence.silver.sessionized_clickstream_events
            WHERE event_time >= CAST(? AS DATE)
              AND event_time < DATE_ADD(CAST(? AS DATE), 1)
              AND derived_session_id IS NOT NULL
              AND event_type IN ('view', 'cart', 'purchase')
        ),

        session_presence AS (
            SELECT
                derived_session_id,
                MAX(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS has_view,
                MAX(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS has_cart,
                MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
            FROM filtered_events
            GROUP BY derived_session_id
        ),

        session_times AS (
            SELECT
                derived_session_id,
                MIN(CASE WHEN event_type = 'view' THEN event_time END) AS first_view_time,
                MIN(CASE WHEN event_type = 'cart' THEN event_time END) AS first_cart_time,
                MIN(CASE WHEN event_type = 'purchase' THEN event_time END) AS first_purchase_time
            FROM filtered_events
            GROUP BY derived_session_id
        ),

        product_times AS (
            SELECT
                derived_session_id,
                user_id,
                product_id,
                MIN(CASE WHEN event_type = 'view' THEN event_time END) AS first_view_time,
                MIN(CASE WHEN event_type = 'cart' THEN event_time END) AS first_cart_time,
                MIN(CASE WHEN event_type = 'purchase' THEN event_time END) AS first_purchase_time
            FROM filtered_events
            GROUP BY derived_session_id, user_id, product_id
        ),

        product_flags AS (
            SELECT
                *,
                CASE WHEN first_view_time IS NOT NULL
                      AND first_cart_time IS NOT NULL
                      AND first_view_time < first_cart_time
                     THEN 1 ELSE 0 END AS view_then_cart,
                CASE WHEN first_cart_time IS NOT NULL
                      AND first_purchase_time IS NOT NULL
                      AND first_cart_time < first_purchase_time
                     THEN 1 ELSE 0 END AS cart_then_purchase,
                CASE WHEN first_view_time IS NOT NULL
                      AND first_cart_time IS NOT NULL
                      AND first_purchase_time IS NOT NULL
                      AND first_view_time < first_cart_time
                      AND first_cart_time < first_purchase_time
                     THEN 1 ELSE 0 END AS full_journey
            FROM product_times
        ),

        same_product_sessions AS (
            SELECT
                derived_session_id,
                MAX(view_then_cart) AS has_same_product_view_cart,
                MAX(cart_then_purchase) AS has_same_product_cart_purchase,
                MAX(full_journey) AS has_same_product_full_journey
            FROM product_flags
            GROUP BY derived_session_id
        ),

        session_product_count AS (
            SELECT COUNT(*) AS total_pairs FROM product_flags
        ),

        session_count AS (
            SELECT COUNT(*) AS total_sessions FROM session_presence
        ),

        funnel_counts AS (
            SELECT 'sessions_with_view' AS metric_name, 'session' AS entity_level,
                   SUM(has_view) AS metric_count, COUNT(*) AS denominator_count
            FROM session_presence

            UNION ALL
            SELECT 'sessions_with_cart', 'session', SUM(has_cart), COUNT(*)
            FROM session_presence

            UNION ALL
            SELECT 'sessions_with_purchase', 'session', SUM(has_purchase), COUNT(*)
            FROM session_presence

            UNION ALL
            SELECT 'sessions_view_then_cart', 'session',
                   SUM(CASE WHEN first_view_time IS NOT NULL
                             AND first_cart_time IS NOT NULL
                             AND first_view_time < first_cart_time
                            THEN 1 ELSE 0 END), COUNT(*)
            FROM session_times

            UNION ALL
            SELECT 'sessions_cart_then_purchase', 'session',
                   SUM(CASE WHEN first_cart_time IS NOT NULL
                             AND first_purchase_time IS NOT NULL
                             AND first_cart_time < first_purchase_time
                            THEN 1 ELSE 0 END), COUNT(*)
            FROM session_times

            UNION ALL
            SELECT 'sessions_ordered_view_cart_purchase', 'session',
                   SUM(CASE WHEN first_view_time IS NOT NULL
                             AND first_cart_time IS NOT NULL
                             AND first_purchase_time IS NOT NULL
                             AND first_view_time < first_cart_time
                             AND first_cart_time < first_purchase_time
                            THEN 1 ELSE 0 END), COUNT(*)
            FROM session_times

            UNION ALL
            SELECT 'sessions_same_product_view_cart', 'session',
                   SUM(has_same_product_view_cart), COUNT(*)
            FROM same_product_sessions

            UNION ALL
            SELECT 'sessions_same_product_cart_purchase', 'session',
                   SUM(has_same_product_cart_purchase), COUNT(*)
            FROM same_product_sessions

            UNION ALL
            SELECT 'sessions_same_product_full_journey', 'session',
                   SUM(has_same_product_full_journey), COUNT(*)
            FROM same_product_sessions

            UNION ALL
            SELECT 'product_pairs_view_then_cart', 'session_product_pair',
                   SUM(view_then_cart), COUNT(*)
            FROM product_flags

            UNION ALL
            SELECT 'product_pairs_cart_then_purchase', 'session_product_pair',
                   SUM(cart_then_purchase), COUNT(*)
            FROM product_flags

            UNION ALL
            SELECT 'product_pairs_full_journey', 'session_product_pair',
                   SUM(full_journey), COUNT(*)
            FROM product_flags
        )

        SELECT
            metric_name,
            entity_level,
            metric_count,
            denominator_count,
            CASE
                WHEN denominator_count > 0
                THEN metric_count / denominator_count
                ELSE 0
            END AS rate
        FROM funnel_counts
        ORDER BY entity_level, metric_name
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (start_date, end_date))
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=300)
def load_recommendation_evaluation():
    query = """
        SELECT *
        FROM ecommerce_intelligence.gold.multi_product_recommendation_evaluation
        ORDER BY model_name
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=300)
def load_context_aware_evaluation():
    query = """
        SELECT
            context_size_group,
            model_name,
            users,
            mean_recall_at_10,
            hit_rate,
            recommendation_availability,
            avg_target_products,
            total_hits,
            evaluation_period,
            context_period,
            evaluation_k
        FROM ecommerce_intelligence.gold.context_aware_recommendation_evaluation
        ORDER BY
            CASE context_size_group
                WHEN '1' THEN 1
                WHEN '2-3' THEN 2
                WHEN '4-5' THEN 3
                WHEN '6-10' THEN 4
                WHEN '11+' THEN 5
                ELSE 6
            END,
            model_name
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)


try:
    with st.spinner("Loading analytics from Databricks..."):
        daily = load_daily_performance()

    if daily.empty:
        st.warning("The daily performance table returned no data.")
        st.stop()

    daily["event_date"] = pd.to_datetime(daily["event_date"])

    # st.write("Daily Performance Columns:", daily.columns.tolist())
    # st.dataframe(daily.head())

    # Dashboard date-range filter
    st.subheader("Analysis Period")

    min_date = daily["event_date"].min().date()
    max_date = daily["event_date"].max().date()

    selected_dates = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(selected_dates, (tuple, list)):
        if len(selected_dates) == 2:
            start_date, end_date = selected_dates
        elif len(selected_dates) == 1:
            st.info("Please select an end date to complete the date range.")
            st.stop()
        else:
            st.info("Please select a date range.")
            st.stop()
    else:
        start_date = selected_dates
        end_date = selected_dates

    filtered_daily = daily[
        (daily["event_date"].dt.date >= start_date)
        & (daily["event_date"].dt.date <= end_date)
    ].copy()

    if filtered_daily.empty:
        st.warning("No data is available for the selected date range.")
        st.stop()

    # Executive KPIs for the selected date range
    total_events = int(filtered_daily["total_events"].sum())
    total_views = int(filtered_daily["views"].sum())
    total_carts = int(filtered_daily["carts"].sum())
    total_purchases = int(filtered_daily["purchases"].sum())
    total_sessions = int(filtered_daily["source_sessions"].sum())

    purchase_event_share = (
        total_purchases / total_events * 100
        if total_events
        else 0
    )

    st.success("Connected to Databricks Gold tables.")


    # Executive KPIs
    st.subheader("Business Overview")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    col1.metric("Total Events", f"{total_events:,}")
    col2.metric("Product Views", f"{total_views:,}")
    col3.metric("Cart Events", f"{total_carts:,}")
    col4.metric("Purchase Events", f"{total_purchases:,}")
    col5.metric("Session Count Sum", f"{total_sessions:,}")
    col6.metric(
        "Purchase Event Share",
        f"{purchase_event_share:.2f}%",
        help=(
            "Purchase events divided by all recorded events. "
            "This is an event share, not a customer conversion rate."
        ),
    )

    view_to_cart_event_rate = (
        total_carts / total_views if total_views else 0
    )
    cart_to_purchase_event_rate = (
        total_purchases / total_carts if total_carts else 0
    )

    st.subheader("Event-Based Conversion Indicators")

    rate_col1, rate_col2 = st.columns(2)

    rate_col1.metric(
        "Cart Events / View Events",
        f"{view_to_cart_event_rate:.2%}",
        help=(
            "Total cart events divided by total product-view events. "
            "This is an event-volume ratio, not a session-level conversion rate."
        ),
    )

    rate_col2.metric(
        "Purchase Events / Cart Events",
        f"{cart_to_purchase_event_rate:.2%}",
        help=(
            "Total purchase events divided by total cart events. "
            "This is an event-volume ratio, not a session-level conversion rate."
        ),
    )

    st.caption(
        "Session Count Sum is the sum of daily sessions. "
        "Active users are reported as daily counts and should not be "
        "summed to estimate monthly unique customers."
    )

    # Daily trends
    st.subheader("Daily Activity Trends")

    metric_choice = st.selectbox(
        "Choose a metric",
        options=[
            "total_events",
            "active_users",
            "source_sessions",
            "views",
            "carts",
            "purchases",
        ],
        format_func=lambda value: {
            "total_events": "Total Events",
            "active_users": "Daily Active Users",
            "source_sessions": "Daily Sessions",
            "views": "Product Views",
            "carts": "Cart Events",
            "purchases": "Purchase Events",
        }[value],
    )

    chart = px.line(
        filtered_daily,
        x="event_date",
        y=metric_choice,
        markers=True,
        title="Daily " + metric_choice.replace("_", " ").title(),
        labels={
            "event_date": "Date",
            metric_choice: "Count",
        },
    )

    chart.update_layout(
        hovermode="x unified",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(chart, width="stretch")

    # Daily event-based conversion indicators
    st.subheader("Daily Event-Based Conversion Trends")

    daily_conversion = filtered_daily.copy()

    daily_conversion["cart_to_view_rate"] = (
        daily_conversion["carts"]
        / daily_conversion["views"].replace(0, float("nan"))
        * 100
    )

    daily_conversion["purchase_to_cart_rate"] = (
        daily_conversion["purchases"]
        / daily_conversion["carts"].replace(0, float("nan"))
        * 100
    )

    conversion_metric = st.selectbox(
        "Choose a conversion indicator",
        options=[
            "cart_to_view_rate",
            "purchase_to_cart_rate",
        ],
        format_func=lambda value: {
            "cart_to_view_rate": "Cart Events / View Events (%)",
            "purchase_to_cart_rate": "Purchase Events / Cart Events (%)",
        }[value],
    )

    conversion_chart = px.line(
        daily_conversion,
        x="event_date",
        y=conversion_metric,
        markers=True,
        title={
            "cart_to_view_rate": "Daily Cart-to-View Event Ratio",
            "purchase_to_cart_rate": "Daily Purchase-to-Cart Event Ratio",
        }[conversion_metric],
        labels={
            "event_date": "Date",
            conversion_metric: "Event-Based Ratio (%)",
        },
    )

    conversion_chart.update_layout(
        hovermode="x unified",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(conversion_chart, width="stretch")

    st.caption(
        "These are daily event-count ratios, not session-level or "
        "customer-level conversion rates."
    )


    # Dynamic Business Highlights
    st.subheader("Business Highlights")

    if not filtered_daily.empty:
        peak_day = filtered_daily.loc[
            filtered_daily["total_events"].idxmax()
        ]

        lowest_day = filtered_daily.loc[
            filtered_daily["total_events"].idxmin()
        ]

        purchase_share = (
            filtered_daily["purchases"]
            / filtered_daily["total_events"].replace(0, float("nan"))
            * 100
        )

        highest_purchase_share_idx = purchase_share.idxmax()
        highest_purchase_share_day = filtered_daily.loc[
            highest_purchase_share_idx
        ]

        highlight_col1, highlight_col2, highlight_col3 = st.columns(3)


        highlight_col1.metric(
            "Peak Activity Day",
            pd.to_datetime(peak_day["event_date"]).strftime("%d %b %Y"),
        )
        highlight_col1.caption(
            f"{int(peak_day['total_events']):,} events"
        )

        highlight_col2.metric(
            "Lowest Activity Day",
            pd.to_datetime(lowest_day["event_date"]).strftime("%d %b %Y"),
        )
        highlight_col2.caption(
            f"{int(lowest_day['total_events']):,} events"
        )

        highlight_col3.metric(
            "Highest Purchase Event Share",
            f"{purchase_share.loc[highest_purchase_share_idx]:.2f}%",
        )
        highlight_col3.caption(
            pd.to_datetime(
                highest_purchase_share_day["event_date"]
            ).strftime("%d %b %Y")
        )

    else:
        st.info("No daily data available for the selected period.")


    # Daily data table
    with st.expander("Inspect daily performance data"):
        st.dataframe(
            filtered_daily,
            width="stretch",
            hide_index=True,
        )

    st.caption("Data source: ecommerce_intelligence.gold.daily_performance")

    # Customer Journey & Funnel
    st.divider()

    st.caption(
        f"Selected analysis period: "
        f"{start_date.strftime('%d %b %Y')} – "
        f"{end_date.strftime('%d %b %Y')}"
    )

    st.header("Customer Journey & Funnel")
    st.caption(
        "Session-level metrics and session-product-pair metrics "
        "are shown separately because they use different denominators."
    )

    with st.spinner("Loading customer journey funnel..."):
        funnel = load_customer_journey_funnel(start_date, end_date)

    if funnel.empty:
        st.warning("The customer journey funnel table returned no data.")
    else:
        funnel["rate_pct"] = funnel["rate"].astype(float) * 100

        session_metrics = funnel[
            funnel["entity_level"] == "session"
        ].copy()

        pair_metrics = funnel[
            funnel["entity_level"] == "session_product_pair"
        ].copy()


        # Executive-level funnel conversion KPIs
        session_counts = (
            session_metrics
            .set_index("metric_name")["metric_count"]
            .to_dict()
        )

        sessions_with_view = int(
            session_counts.get("sessions_with_view", 0)
        )
        sessions_with_cart = int(
            session_counts.get("sessions_with_cart", 0)
        )
        sessions_view_then_cart = int(
            session_counts.get("sessions_view_then_cart", 0)
        )
        sessions_cart_then_purchase = int(
            session_counts.get("sessions_cart_then_purchase", 0)
        )
        sessions_ordered_full = int(
            session_counts.get(
                "sessions_ordered_view_cart_purchase", 0
            )
        )
        sessions_same_product_full = int(
            session_counts.get(
                "sessions_same_product_full_journey", 0
            )
        )

        view_to_cart_rate = (
            sessions_view_then_cart / sessions_with_view
            if sessions_with_view else 0
        )

        cart_to_purchase_rate = (
            sessions_cart_then_purchase / sessions_with_cart
            if sessions_with_cart else 0
        )

        full_journey_rate = (
            sessions_ordered_full / sessions_with_view
            if sessions_with_view else 0
        )

        same_product_full_rate = (
            sessions_same_product_full / sessions_with_view
            if sessions_with_view else 0
        )

        st.subheader("Funnel Conversion KPIs")

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        kpi1.metric(
            "View → Cart",
            f"{view_to_cart_rate:.2%}",
            help=(
                f"{sessions_view_then_cart:,} sessions progressed "
                f"from view to cart out of "
                f"{sessions_with_view:,} sessions containing a view."
            ),
        )

        kpi2.metric(
            "Cart → Purchase",
            f"{cart_to_purchase_rate:.2%}",
            help=(
                f"{sessions_cart_then_purchase:,} sessions progressed "
                f"from cart to purchase out of "
                f"{sessions_with_cart:,} sessions containing a cart."
            ),
        )

        kpi3.metric(
            "Ordered Full Journey",
            f"{full_journey_rate:.2%}",
            help=(
                f"{sessions_ordered_full:,} sessions completed "
                f"view → cart → purchase in timestamp order, "
                f"out of {sessions_with_view:,} sessions containing a view."
            ),
        )

        kpi4.metric(
            "Same-Product Full Journey",
            f"{same_product_full_rate:.2%}",
            help=(
                f"{sessions_same_product_full:,} sessions completed "
                f"view → cart → purchase for the same product, "
                f"out of {sessions_with_view:,} sessions containing a view."
            ),
        )


        st.subheader("Session-Level Journey")

        preferred_session_metrics = [
            "sessions_with_view",
            "sessions_view_then_cart",
            "sessions_with_cart",
            "sessions_cart_then_purchase",
            "sessions_with_purchase",
            "sessions_view_cart_purchase",
            "sessions_ordered_view_cart_purchase",
            "sessions_same_product_cart_purchase",
            "sessions_same_product_full_journey",
        ]

        available_session_metrics = session_metrics[
            session_metrics["metric_name"].isin(
                preferred_session_metrics
            )
        ].copy()

        if not available_session_metrics.empty:
            available_session_metrics["metric_name"] = pd.Categorical(
                available_session_metrics["metric_name"],
                categories=preferred_session_metrics,
                ordered=True,
            )

            available_session_metrics = (
                available_session_metrics.sort_values("metric_name")
            )


            session_labels = {
                "sessions_with_view": "Sessions with a view",
                "sessions_view_then_cart": "View → Cart",
                "sessions_with_cart": "Sessions with a cart",
                "sessions_cart_then_purchase": "Cart → Purchase",
                "sessions_with_purchase": "Sessions with a purchase",
                "sessions_view_cart_purchase": "View → Cart → Purchase",
                "sessions_ordered_view_cart_purchase": "Ordered full journey",
                "sessions_same_product_cart_purchase": "Same-product Cart → Purchase",
                "sessions_same_product_full_journey": "Same-product full journey",
            }

            available_session_metrics["metric_label"] = (
                available_session_metrics["metric_name"]
                .astype(str)
                .map(session_labels)
            )

            session_chart = px.bar(
                available_session_metrics,
                x="metric_label",
                y="rate_pct",
                hover_data=["metric_count", "denominator_count"],
                title="Session Journey Rates",
                labels={
                    "metric_label": "Journey Stage",
                    "rate_pct": "Rate (%)",
                    "metric_count": "Sessions",
                    "denominator_count": "Total Sessions",
                },
                text="rate_pct",
            )

            session_chart.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
            )

            session_chart.update_layout(
                yaxis_range=[0, 110],
                xaxis_tickangle=-30,
                margin=dict(l=20, r=20, t=60, b=110),
            )



            st.plotly_chart(
                session_chart,
                width="stretch",
            )

            st.dataframe(
                available_session_metrics[
                    [
                        "metric_name",
                        "metric_count",
                        "denominator_count",
                        "rate_pct",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No matching session-level metrics were found.")

        st.subheader("Session–Product-Pair Journey")


        if not pair_metrics.empty:
            pair_labels = {
                "product_pairs_view_then_cart": "View → Cart",
                "product_pairs_cart_then_purchase": "Cart → Purchase",
                "product_pairs_full_journey": "Full Journey",
            }

            available_pair_metrics = pair_metrics.copy()

            available_pair_metrics["metric_label"] = (
                available_pair_metrics["metric_name"]
                .astype(str)
                .map(pair_labels)
            )

            # Keep only the three expected metrics with readable labels.
            available_pair_metrics = available_pair_metrics.dropna(
                subset=["metric_label"]
            )

            pair_chart = px.bar(
                available_pair_metrics,
                x="metric_label",
                y="rate_pct",
                hover_data=["metric_count", "denominator_count"],
                title="Session–Product-Pair Journey Rates",
                labels={
                    "metric_label": "Journey Stage",
                    "rate_pct": "Rate (%)",
                    "metric_count": "Session–Product Pairs",
                    "denominator_count": "Total Session–Product Pairs",
                },
                text="rate_pct",
            )

            pair_chart.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
            )

            if not available_pair_metrics.empty:
                max_rate = float(
                    available_pair_metrics["rate_pct"].max()
                )
                pair_chart.update_layout(
                    yaxis_range=[0, max(3, max_rate * 1.25)],
                    xaxis_tickangle=-20,
                    margin=dict(l=20, r=20, t=60, b=80),
                )

            st.plotly_chart(
                pair_chart,
                width="stretch",
            )

            st.dataframe(
                available_pair_metrics[
                    [
                        "metric_name",
                        "metric_count",
                        "denominator_count",
                        "rate_pct",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No session–product-pair metrics were found.")


        st.caption(
            "Source: ecommerce_intelligence.gold.customer_journey_funnel"
        )

    # Recommendation Intelligence
    st.divider()
    st.header("Recommendation Intelligence")
    st.caption(
        "Multi-product recommendations evaluated on purchases "
        "from October 29–31, 2019, using browsing context "
        "from October 25–28, 2019."
    )

    with st.spinner("Loading recommendation evaluation results..."):
        recommendation_eval = load_recommendation_evaluation()

    if recommendation_eval.empty:
        st.warning("No recommendation evaluation results were found.")
    else:
        # Convert evaluation metrics to percentages for display.
        recommendation_eval["recall_pct"] = (
            recommendation_eval["mean_user_recall_at_10"].astype(float) * 100
        )
        recommendation_eval["hit_rate_pct"] = (
            recommendation_eval["hit_rate_at_10"].astype(float) * 100
        )
        recommendation_eval["availability_pct"] = (
            recommendation_eval["recommendation_availability"].astype(float) * 100
        )

        model_labels = {
            "multi_product_cooccurrence": "Multi-product Co-occurrence",
            "multi_product_hybrid_rrf": "Multi-product Hybrid RRF",
            "multi_product_sequential": "Multi-product Sequential",
        }

        recommendation_eval["model_label"] = (
            recommendation_eval["model_name"]
            .map(model_labels)
            .fillna(recommendation_eval["model_name"])
        )

        st.subheader("Model Performance Comparison")

        metric_to_plot = st.selectbox(
            "Choose an evaluation metric",
            options=[
                "recall_pct",
                "hit_rate_pct",
                "availability_pct",
            ],
            format_func=lambda value: {
                "recall_pct": "Recall@10",
                "hit_rate_pct": "Hit Rate@10",
                "availability_pct": "Recommendation Availability",
            }[value],
            key="recommendation_metric",
        )

        metric_labels = {
            "recall_pct": "Recall@10 (%)",
            "hit_rate_pct": "Hit Rate@10 (%)",
            "availability_pct": "Recommendation Availability (%)",
        }

        recommendation_chart = px.bar(
            recommendation_eval.sort_values(metric_to_plot, ascending=False),
            x="model_label",
            y=metric_to_plot,
            text=metric_to_plot,
            hover_data=[
                "eligible_users",
                "total_hits",
                "k",
            ],
            title=metric_labels[metric_to_plot],
            labels={
                "model_label": "Recommendation Model",
                metric_to_plot: metric_labels[metric_to_plot],
                "eligible_users": "Eligible Users",
                "total_hits": "Total Hits",
                "k": "Recommendations per User",
            },
        )

        recommendation_chart.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            cliponaxis=False,
        )

        recommendation_chart.update_layout(
            yaxis_title=metric_labels[metric_to_plot],
            xaxis_title="Recommendation Model",
            xaxis_tickangle=-15,
            margin=dict(l=20, r=20, t=60, b=90),
        )

        st.plotly_chart(
            recommendation_chart,
            width="stretch",
        )

        st.subheader("Evaluation Summary")

        display_eval = recommendation_eval[
            [
                "model_label",
                "eligible_users",
                "mean_user_recall_at_10",
                "hit_rate_at_10",
                "total_hits",
                "recommendation_availability",
            ]
        ].copy()

        display_eval = display_eval.rename(
            columns={
                "model_label": "Model",
                "eligible_users": "Eligible Users",
                "mean_user_recall_at_10": "Recall@10",
                "hit_rate_at_10": "Hit Rate@10",
                "total_hits": "Total Hits",
                "recommendation_availability": "Availability",
            }
        )

        for column in ["Recall@10", "Hit Rate@10", "Availability"]:
            display_eval[column] = display_eval[column].astype(float).map(
                lambda value: f"{value:.2%}"
            )

        st.dataframe(
            display_eval,
            width="stretch",
            hide_index=True,
        )

        best_model = recommendation_eval.loc[
            recommendation_eval["mean_user_recall_at_10"].astype(float).idxmax()
        ]

        st.info(
            f"Best model by Recall@10: "
            f"{model_labels.get(best_model['model_name'], best_model['model_name'])}. "
            f"Recall@10 = {float(best_model['mean_user_recall_at_10']):.2%}; "
            f"Hit Rate@10 = {float(best_model['hit_rate_at_10']):.2%}."
        )


        st.subheader("Business Insights")

        insight_col1, insight_col2, insight_col3 = st.columns(3)

        best_recall = float(best_model["mean_user_recall_at_10"])
        best_hit_rate = float(best_model["hit_rate_at_10"])
        best_availability = float(best_model["recommendation_availability"])
        eligible_users = int(best_model["eligible_users"])

        insight_col1.metric(
            "Eligible Customers",
            f"{eligible_users:,}",
            help="Customers included in the common recommendation evaluation cohort.",
        )

        insight_col2.metric(
            "Purchase Target Recall@10",
            f"{best_recall:.2%}",
            help="Average fraction of each customer's held-out purchased products recovered in the top 10 recommendations.",
        )

        insight_col3.metric(
            "Recommendation Availability",
            f"{best_availability:.2%}",
            help="Fraction of eligible customers for whom recommendations were available.",
        )

        st.markdown(
            f"""
            **What this means for the business**

            - **Best current approach:** Multi-product co-occurrence achieves
              {best_recall:.2%} Recall@10 and a {best_hit_rate:.2%} hit rate
              on the evaluated cohort.
            - **Recommendation relevance:** The model recovers some of the
              products customers later purchased, but there is still room to
              improve the top-10 recommendations.
            - **Coverage:** Recommendations are available for
              {best_availability:.2%} of eligible customers. The remaining
              gap suggests that fallback recommendations could help.
            - **Business next step:** Compare performance across customer
              browsing-context sizes to determine whether the model works
              differently for customers who view few products versus many.
            """
        )

        # Customer Context Evaluation
        st.divider()
        st.header("Recommendation Performance by Customer Context")
        st.caption(
            "Compare recommendation quality across customers grouped by "
            "the number of distinct products viewed from October 25–28, 2019. "
            "Purchase targets are from October 29–31, 2019."
        )

        context_eval = load_context_aware_evaluation()

        if context_eval.empty:
            st.warning("No customer-context evaluation results were found.")
        else:
            metric_options = {
                "Recall@10": "mean_recall_at_10",
                "Hit Rate@10": "hit_rate",
                "Recommendation Availability": "recommendation_availability",
            }

            selected_metric = st.selectbox(
                "Choose a metric",
                options=list(metric_options.keys()),
                key="context_evaluation_metric",
            )

            metric_column = metric_options[selected_metric]

            context_eval["context_size_group"] = pd.Categorical(
                context_eval["context_size_group"].astype(str),
                categories=["1", "2-3", "4-5", "6-10", "11+"],
                ordered=True,
            )

            context_eval = context_eval.sort_values(
                ["context_size_group", "model_name"]
            )

            chart_data = context_eval.copy()
            chart_data["context_group_label"] = (
                chart_data["context_size_group"].astype(str)
            )
            chart_data["metric_pct"] = chart_data[metric_column] * 100

            model_labels = {
                "multi_product_cooccurrence": "Multi-product Co-occurrence",
                "multi_product_hybrid_rrf": "Multi-product Hybrid RRF",
                "multi_product_sequential": "Multi-product Sequential",
            }

            chart_data["model_label"] = (
                chart_data["model_name"]
                .map(model_labels)
                .fillna(chart_data["model_name"])
            )



            context_chart = px.bar(
                chart_data,
                x="context_group_label",
                y="metric_pct",
                color="model_label",
                barmode="group",
                category_orders={
                    "context_group_label": ["1", "2-3", "4-5", "6-10", "11+"]
                },
                title=f"{selected_metric} by Browsing Context Size",
                labels={
                    "context_group_label": "Distinct Products Viewed",
                    "metric_pct": f"{selected_metric} (%)",
                    "model_label": "Recommendation Model",
                },
                hover_data={
                    "users": True,
                    "metric_pct": ":.2f",
                    "context_group_label": True,
                    "model_label": True,
                },
            )

            context_chart.update_layout(
                hovermode="x unified",
                margin=dict(l=20, r=20, t=60, b=20),
                legend_title_text="Recommendation Model",
            )

            context_chart.update_traces(
                texttemplate="%{y:.1f}%",
                textposition="outside",
                cliponaxis=False,
            )

            st.plotly_chart(
                context_chart,
                width="stretch",
            )

            st.subheader("Context-Level Evaluation Summary")

            summary_columns = [
                "context_size_group",
                "model_name",
                "users",
                "mean_recall_at_10",
                "hit_rate",
                "recommendation_availability",
                "avg_target_products",
            ]

            context_summary = context_eval[
                [
                    "context_size_group",
                    "model_name",
                    "users",
                    "mean_recall_at_10",
                    "hit_rate",
                    "recommendation_availability",
                    "avg_target_products",
                ]
            ].copy()

            context_summary["context_size_group"] = (
                context_summary["context_size_group"].astype(str)
            )

            context_summary["model_name"] = (
                context_summary["model_name"].map(model_labels)
            )

            context_summary = context_summary.rename(
                columns={
                    "context_size_group": "Products Viewed",
                    "model_name": "Recommendation Model",
                    "users": "Eligible Users",
                    "mean_recall_at_10": "Recall@10",
                    "hit_rate": "Hit Rate@10",
                    "recommendation_availability": "Availability",
                    "avg_target_products": "Avg. Purchase Targets",
                }
            )

            for column in ["Recall@10", "Hit Rate@10", "Availability"]:
                context_summary[column] = context_summary[column].map(
                    "{:.2%}".format
                )

            context_summary["Avg. Purchase Targets"] = (
                context_summary["Avg. Purchase Targets"].map("{:.2f}".format)
            )

            st.dataframe(
                context_summary,
                width="stretch",
                hide_index=True,
            )


            best_row = context_eval.loc[
                context_eval.groupby("context_size_group", observed=True)[
                    "mean_recall_at_10"
                ].idxmax()
            ]

            st.subheader("Eligible Customers by Browsing Context")

            context_user_counts = (
                context_eval[
                    ["context_size_group", "users"]
                ]
                .drop_duplicates(subset=["context_size_group"])
                .copy()
            )

            context_user_counts["context_size_group"] = (
                context_user_counts["context_size_group"].astype(str)
            )

            context_user_counts = context_user_counts.rename(
                columns={
                    "context_size_group": "Products Viewed",
                    "users": "Eligible Customers",
                }
            )

            st.dataframe(
                context_user_counts,
                width="stretch",
                hide_index=True,
            )
            st.subheader("Best Model for Each Context Group")


            best_model_display = best_row[
                [
                    "context_size_group",
                    "model_name",
                    "users",
                    "mean_recall_at_10",
                    "hit_rate",
                ]
            ].copy()

            best_model_display["context_size_group"] = (
                best_model_display["context_size_group"].astype(str)
            )

            best_model_display["model_name"] = (
                best_model_display["model_name"]
                .map(model_labels)
                .fillna(best_model_display["model_name"])
            )

            best_model_display = best_model_display.rename(
                columns={
                    "context_size_group": "Products Viewed",
                    "model_name": "Best Recommendation Model",
                    "users": "Eligible Customers",
                    "mean_recall_at_10": "Recall@10",
                    "hit_rate": "Hit Rate@10",
                }
            )

            for column in ["Recall@10", "Hit Rate@10"]:
                best_model_display[column] = (
                    best_model_display[column].map("{:.2%}".format)
                )

            st.dataframe(
                best_model_display,
                width="stretch",
                hide_index=True,
            )


            st.subheader("Business Insights")

            best_overall = context_eval.loc[
                context_eval["mean_recall_at_10"].idxmax()
            ]

            best_context = best_row.copy()

            strongest_context = best_context.loc[
                best_context["mean_recall_at_10"].idxmax()
            ]

            weakest_context = best_context.loc[
                best_context["mean_recall_at_10"].idxmin()
            ]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Best Context-Group Recall@10",
                    f"{strongest_context['mean_recall_at_10']:.2%}",
                    help="Highest Recall@10 achieved by the best model within any browsing-context group.",
                )

            with col2:
                st.metric(
                    "Lowest Context-Group Recall@10",
                    f"{weakest_context['mean_recall_at_10']:.2%}",
                    help="Lowest Recall@10 achieved by the best model within any browsing-context group.",
                )

            with col3:
                st.metric(
                    "Context Groups Evaluated",
                    str(context_eval["context_size_group"].nunique()),
                )



            st.markdown("**What this means for the business**")

            best_models = best_context["model_name"].map(
                lambda name: model_labels.get(name, name)
            )

            if best_models.nunique() == 1:
                consistency_message = (
                    f"{best_models.iloc[0]} ranked first in all "
                    f"{len(best_context)} browsing-context groups."
                )
            else:
                consistency_message = (
                    "Different models ranked first across the browsing-context groups."
                )

            st.markdown(
                f"""
                - **Best-performing context:** The **{strongest_context['context_size_group']}**
                browsing group achieved the highest best-model Recall@10 of
                **{strongest_context['mean_recall_at_10']:.2%}**.

                - **Weakest context:** The **{weakest_context['context_size_group']}**
                browsing group achieved the lowest best-model Recall@10 of
                **{weakest_context['mean_recall_at_10']:.2%}**.

                - **Model consistency:** {consistency_message}

                - **Business opportunity:** Test context-specific ranking strategies
                and fallback recommendations, especially for browsing groups with
                lower Recall@10.

                - **Evaluation scope:** Results use browsing context from
                October 25–28, 2019, and purchase targets from October 29–31, 2019.
                These are offline evaluation results, not evidence of a live
                production uplift.
                """
            )






except Exception:
    logger.exception("Dashboard execution failed.")

    st.error("Unable to load dashboard data.")

    st.caption(
        "Please try again later. If the issue persists, "
        "contact the application administrator."
    )


## python -m streamlit run app.py

## python -s -m streamlit run app.py --server.port 8502

## docker build --no-cache -t ecommerce-intelligence-dashboard:v2 .