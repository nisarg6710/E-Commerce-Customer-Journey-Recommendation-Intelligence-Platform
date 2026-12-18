# E-Commerce Customer Journey & Recommendation Intelligence Platform

An end-to-end e-commerce intelligence platform built using **Databricks, Apache Spark, PySpark, Delta Lake, MLflow, and Streamlit**. The platform transforms large-scale clickstream data into customer journey analytics, purchase-intent predictions, behavioral segments, and product recommendations.

---

## 1. Project Overview

E-commerce platforms generate millions of customer interaction events, including product views, cart additions, and purchases. Converting these interactions into actionable intelligence requires scalable data engineering, behavioral analytics, and recommendation systems.

This project develops a scalable analytics and recommendation platform using a 5.27 GB e-commerce clickstream dataset.

The platform focuses on five capabilities:

- **Customer Journey Analytics:** Understand browsing, cart, and purchase behavior through session-level and session-product-level funnel analysis.
- **Purchase-Intent Prediction:** Predict whether a browsing session will result in a purchase using behavioral features.
- **Customer Segmentation:** Identify behavioral customer groups using distributed K-Means clustering.
- **Product Recommendation:** Develop and compare co-occurrence, sequential, and hybrid recommendation strategies.
- **Business Intelligence:** Present analytical results through an interactive Streamlit dashboard connected to Databricks Gold tables.

The data engineering, feature engineering, model training, evaluation, and MLflow workflows execute in Databricks. The Streamlit application runs separately as the presentation layer and retrieves analytical results through Databricks SQL.

## 2. Dataset

**Dataset:** [E-Commerce Clickstream Dataset (5.27 GB)](https://www.kaggle.com/datasets/yashwant020/ecommerce-clickstream-dataset-5-27-gb)

The dataset contains October 2019 e-commerce interaction events.

| Attribute | Description |
|---|---|
| `event_time` | Timestamp of the interaction |
| `event_type` | View, cart, or purchase |
| `product_id` | Product identifier |
| `category_id` | Product category identifier |
| `category_code` | Hierarchical category information |
| `brand` | Product brand |
| `price` | Product price |
| `user_id` | Customer identifier |
| `user_session` | Original session identifier |

### Dataset Scale

| Metric | Value |
|---|---:|
| Total events | 42,448,764 |
| Unique users | 3,022,290 |
| Unique sessions (original source) | 9,244,421 |
| Unique products | 166,794 |
| Unique categories | 624 |
| Unique brands | 3,445 |

### Event Distribution

| Event type | Count | Share |
|---|---:|---:|
| Views | 40,779,399 | 96.07% |
| Cart additions | 926,516 | 2.18% |
| Purchases | 742,849 | 1.75% |

**Observation period:** October 1–31, 2019.

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL |
| Distributed Processing | Apache Spark, PySpark |
| Data Platform | Databricks |
| Data Storage | Delta Lake, Unity Catalog |
| Data Architecture | Medallion Architecture |
| Machine Learning | Spark ML, Scikit-learn |
| Recommendation Systems | Co-occurrence, Sequential Recommendation, Reciprocal Rank Fusion |
| Experiment Tracking | MLflow |
| Dashboard | Streamlit, Plotly, Pandas |
| Database Connectivity | Databricks SQL Connector |
| Containerization | Docker |
| Dependency Management | pip, requirements.txt |

## 4. System Architecture

The platform follows a Databricks-centered data architecture with a separate dashboard presentation layer.

```mermaid
flowchart TB
    A["E-Commerce Clickstream Dataset<br/>5.27 GB"] --> B["Databricks Ingestion"]
    B --> C["Bronze Layer<br/>Raw Events"]
    C --> D["Silver Layer<br/>Cleaned and Sessionized Events"]
    D --> E["Gold Layer<br/>Analytics and Feature Tables"]

    E --> F["Customer Journey Analytics"]
    E --> G["Purchase-Intent Modeling"]
    E --> H["Customer Segmentation"]
    E --> I["Recommendation Intelligence"]

    G --> J["MLflow Tracking and Model Registry"]
    H --> J
    I --> J

    F --> K["Gold Analytics Tables"]
    G --> K
    H --> K
    I --> K

    K --> L["Databricks SQL Warehouse"]
    L --> M["Streamlit Dashboard"]
    M --> N["Docker Container"]
```

### Medallion Architecture

**Bronze Layer**
- Stores ingested raw clickstream events.
- Preserves the original event-level data for downstream processing.

**Silver Layer**
- Applies data cleaning and standardization.
- Handles event timestamps and sessionization.
- Creates derived session identifiers using a 30-minute inactivity threshold.

**Gold Layer**
- Stores analytical datasets and engineered features.
- Contains customer behavior, session, funnel, segmentation, and recommendation outputs.
- Supports downstream machine learning and dashboard queries.

The data processing and ML workloads remain within Databricks. The local repository contains the Streamlit dashboard and deployment configuration rather than copies of the Databricks datasets or models.

## 5. Core Analytics and Machine Learning

### 5.1 Customer Journey Analytics

Session-level and session-product-pair metrics are analyzed separately because they use different denominators.

Key analytical stages include:

- Product view to cart.
- Cart to purchase.
- Full session journey.
- Same-product view-to-cart-to-purchase journey.

The resulting metrics are persisted in:

`ecommerce_intelligence.gold.customer_journey_funnel`

### 5.2 Purchase-Intent Prediction — M6/M7

Developed a session-level purchase prediction pipeline using behavioral features derived from early session activity.

Selected features include:

- Views and carts in the first three events.
- Unique products and categories interacted with.
- Average observed product price.
- Elapsed time between early session events.

The training, validation, and test datasets contain 3,952,405 sessions in total.

**Model comparison**

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Test ROC-AUC | 0.67435 | 0.67451 |
| Test PR-AUC | 0.22501 | 0.24814 |
| Test F1-score | 0.31438 | 0.31443 |

Random Forest was retained as the leading candidate because it achieved higher PR-AUC, although its F1-score was almost identical to Logistic Regression.

The most influential features were `carts_first3` (55.21%) and `views_first3` (36.56%).

**Registered model:**

`models:/ecommerce_intelligence.gold.purchase_intent_rf/1`

### 5.3 Customer Behavioral Segmentation — M8

Customer-level behavioral features were engineered for 3,022,290 customers.

The clustering workflow included:
- Log transformation of skewed count and duration features.
- Feature vector assembly using Spark ML.
- Standard scaling.
- Evaluation of K-Means configurations for k = 3, 4, 5, and 6.
- Full-population clustering using five clusters.

**Model selection**

| Clusters | Silhouette score |
|---:|---:|
| 3 | 0.3868 |
| 4 | 0.4814 |
| 5 | 0.4996 |
| 6 | 0.4046 |

The five-cluster solution achieved the highest silhouette score among the evaluated configurations.

**Identified behavioral segments**

| Cluster | Customers | Provisional interpretation |
|---|---:|---|
| 0 | 176,050 | High-Intent Buyers |
| 1 | 870,347 | One-Event Visitors |
| 2 | 1,032,095 | Light Browsers |
| 3 | 257,614 | Highly Engaged Explorers |
| 4 | 686,184 | Moderate Engagement Browsers |

All customer assignments and aggregate cluster profiles were persisted in Unity Catalog.

### 5.4 Product Recommendation Intelligence — M9–M13

Multiple recommendation approaches were developed and evaluated:

1. Purchase-popularity recommendations.
2. Session-based product co-occurrence.
3. Sequential product-transition recommendations.
4. Hybrid recommendations using Reciprocal Rank Fusion (RRF).
5. Multi-product recommendation strategies.

The standardized M12 evaluation used:

- Training: October 1–24, 2019.
- Browsing context: October 25–28, 2019.
- Purchase targets: October 29–31, 2019.
- Eligible users: 16,828.

**M12 — Standardized Evaluation**

| Model | Recall@10 | Hit Rate@10 | Availability |
|---|---:|---:|---:|
| Purchase Popularity | 15.20% | 18.31% | 100.00% |
| Session Co-occurrence | 15.05% | 18.04% | 98.12% |
| Hybrid RRF | 14.69% | 17.64% | 98.13% |
| Sequential Transition | 13.23% | 16.03% | 95.48% |

The popularity baseline achieved the strongest relevance metrics in this standardized experiment, while RRF provided the broadest catalog coverage.

**M13 — Multi-Product Recommendation Evaluation**

The later multi-product experiment evaluated recommendations using multiple products viewed by each customer.

| Model | Recall@10 | Hit Rate@10 | Availability |
|---|---:|---:|---:|
| Multi-product Co-occurrence | **17.13%** | **20.48%** | 99.73% |
| Multi-product Hybrid RRF | 16.54% | 19.79% | 99.73% |
| Multi-product Sequential | 15.62% | 18.70% | 99.25% |

Multi-product co-occurrence was the strongest approach among the three M13 strategies.

The M12 and M13 results use different recommendation-context configurations and should not be interpreted as a direct controlled comparison.

### 5.5 Context-Aware Recommendation Evaluation — M14

Recommendation performance was further analyzed across five customer browsing-context groups.

| Browsing context | Co-occurrence Recall@10 |
|---|---:|
| 1 product | 15.22% |
| 2–3 products | 14.92% |
| 4–5 products | 21.89% |
| 6–10 products | 19.90% |
| 11+ products | 16.24% |

Multi-product co-occurrence achieved the highest Recall@10 and hit rate in all five context groups.

The strongest performance was observed for customers who viewed 4–5 distinct products.

## 6. Interactive Business Intelligence Dashboard

The Streamlit dashboard provides a unified interface for exploring analytical results stored in Databricks Gold tables.

### Dashboard Modules

**Executive Overview**
- Total events, views, carts, and purchases.
- Session count sum and purchase event share.
- Daily activity trends.
- Event-based conversion indicators.
- Business highlights.

**Customer Journey & Funnel**
- Session-level funnel conversion.
- Session-product-pair journey metrics.
- Journey stage comparisons.

**Recommendation Intelligence**
- Model performance comparisons.
- Recall@10 and Hit Rate@10.
- Recommendation availability.
- Evaluation summaries.

**Recommendation Performance by Customer Context**
- Performance across browsing-context groups.
- Context-level model comparisons.
- Best-performing recommendation model by context.

The dashboard supports date-range analysis for Executive Overview and Customer Journey & Funnel. Recommendation evaluation uses its fixed offline evaluation cohort.

## 7. Databricks Gold Tables

Important persisted datasets include:

| Table | Purpose |
|---|---|
| `ecommerce_intelligence.gold.daily_performance` | Daily business performance metrics |
| `ecommerce_intelligence.gold.customer_journey_funnel` | Customer journey and funnel metrics |
| `ecommerce_intelligence.gold.purchase_intent_features` | Purchase-intent feature dataset |
| `ecommerce_intelligence.gold.customer_behavior_features` | Customer behavioral features |
| `ecommerce_intelligence.gold.customer_segment_assignments` | Customer cluster assignments |
| `ecommerce_intelligence.gold.customer_segment_profiles` | Aggregate cluster profiles |
| `ecommerce_intelligence.gold.multi_product_recommendation_evaluation` | Multi-product model evaluation |
| `ecommerce_intelligence.gold.context_aware_recommendation_evaluation` | Context-aware recommendation evaluation |

Additional intermediate and evaluation tables are documented in the individual milestone reports.

## 8. Repository Structure

```text
E-Commerce Customer Journey & Recommendation Intelligence Platform/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── .env
│
├── docs/
│   └── modelling/
│       ├── M6_M7_Purchase_Intent_Model.md
│       ├── M8_Customer_Behavioral_Segmentation.md
│       ├── M9_Product_Recommendation_Baseline.md
│       ├── M10_Sequential_Recommendation.md
│       ├── M11_Hybrid_Recommendation_Intelligence.md
│       ├── M12_Standardized_Recommendation_Evaluation.md
│       ├── M13_Multi_Product_Recommendation_Intelligence.md
│       └── M14_Context_Aware_Recommendation_Evaluation.md
│
└── README.md
```

**Note:** `.env` contains local credentials and must never be committed. Databricks notebooks, Delta tables, and ML workloads are maintained and executed in Databricks.

## 9. Local Dashboard Setup

### Prerequisites

- Python 3.12
- Access to the Databricks workspace.
- A running Databricks SQL Warehouse.
- A valid Databricks Personal Access Token (PAT).

### Step 1 — Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd "E-Commerce Customer Journey & Recommendation Intelligence Platform"
```

### Step 2 — Create an environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```cmd
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
DATABRICKS_SERVER_HOSTNAME=your-workspace-hostname
DATABRICKS_HTTP_PATH=your-sql-warehouse-http-path
DATABRICKS_TOKEN=your-personal-access-token
```

Never commit the `.env` file or expose the token in screenshots, logs, or source code.

### Step 5 — Launch Streamlit

```bash
streamlit run app.py
```

Open:

`http://localhost:8501`


## 10. Docker Deployment

The Streamlit dashboard runs in a Docker container and retrieves analytical data from Databricks through the Databricks SQL Connector.

### Prerequisites

- Docker Desktop or Docker Engine.
- A configured `.env` file containing the Databricks connection credentials.
- Docker Compose is not required.

### Step 1 — Build the Docker image

```bash
docker build -t ecommerce-intelligence-dashboard:v5 .
```

### Step 2 — Start the container

```bash
docker run -d \
  --name ecommerce-dashboard \
  --restart unless-stopped \
  -p 8501:8501 \
  --env-file .env \
  ecommerce-intelligence-dashboard:v5
```

For Windows CMD, use:

```cmd
docker run -d --name ecommerce-dashboard --restart unless-stopped -p 8501:8501 --env-file .env ecommerce-intelligence-dashboard:v5
```

### Step 3 — Access the dashboard

Open:

```text
http://localhost:8501
```

### Step 4 — Verify deployment

Check the running container:

```bash
docker ps
```

Check container health:

```bash
docker inspect --format="{{.State.Health.Status}}" ecommerce-dashboard
```

Expected result:

```text
healthy
```

Check the image, restart policy, and health status:

```bash
docker inspect ecommerce-dashboard --format="Image={{.Config.Image}} RestartPolicy={{.HostConfig.RestartPolicy.Name}} Health={{.State.Health.Status}}"
```

The container uses the `unless-stopped` restart policy to automatically restart unless it has been explicitly stopped.

### Docker Configuration

- `Dockerfile` defines the application image, dependencies, startup command, and health check.
- `.dockerignore` excludes unnecessary files and sensitive local configuration from the build context.
- `.streamlit/config.toml` configures server security, browser telemetry, and application behavior.
- `.env` supplies Databricks credentials at runtime and is excluded from version control.

### Useful Docker Commands

| Operation | Command |
|---|---|
| View running containers | `docker ps` |
| View logs | `docker logs ecommerce-dashboard` |
| Follow logs | `docker logs -f ecommerce-dashboard` |
| Stop container | `docker stop ecommerce-dashboard` |
| Start existing container | `docker start ecommerce-dashboard` |
| Restart container | `docker restart ecommerce-dashboard` |
| Check health | `docker inspect --format="{{.State.Health.Status}}" ecommerce-dashboard` |
| Remove container | `docker rm -f ecommerce-dashboard` |


### Cloud Deployment — Render

The Streamlit dashboard is publicly deployed using Render's Docker-based web service.

**Live Application:**

https://ecommerce-customer-journey-dashboard.onrender.com/

**Deployment Configuration:**

- Hosting Platform: Render
- Deployment Method: Dockerfile
- Source Repository: GitHub
- Deployment Branch: `main`
- Compute: Free instance (512 MB RAM)
- Region: Singapore
- Application Port: Dynamically assigned by Render
- Health Check: `/_stcore/health`
- Data Backend: Databricks SQL Warehouse
- Secrets Management: Render Environment Variables

**Deployment Architecture:**

GitHub Repository → Render Docker Build → Streamlit Dashboard → Databricks SQL Warehouse → Gold Delta Tables

**Free-Tier Considerations:**

- The service may sleep after inactivity.
- Initial requests after inactivity may take longer.
- The local filesystem is ephemeral.
- Databricks remains responsible for data processing, storage, and ML workloads.



## 11. Experiment Tracking and Model Management

MLflow was used to track model experiments and persist selected model artifacts.

The project includes:
- Purchase-intent model tracking.
- Customer segmentation model artifacts.
- Recommendation evaluation outputs.
- Registered model references in Unity Catalog.

For reproducibility, individual milestone reports contain experiment IDs, run IDs, model URIs, evaluation configurations, and persisted table references where available.

## 12. Limitations and Future Improvements

The current platform establishes scalable offline analytics and model evaluation. Several areas remain open for further development:

- Validate purchase-intent performance across different time periods.
- Investigate probability calibration and cost-sensitive thresholds.
- Evaluate recommendation quality using NDCG@10 and additional ranking metrics.
- Explore hybrid ranking strategies and context-specific recommendation selection.
- Investigate cold-start fallback strategies.
- Evaluate recommendation performance through online experiments.
- Extend the architecture with real-time event ingestion and streaming intelligence.

The current offline recommendation metrics do not establish causal conversion lift, revenue impact, or production recommendation effectiveness.

## 13. Detailed Technical Documentation

The following reports contain the implementation details, methodologies, metrics, validation results, and limitations for the modelling milestones.

| Milestone | Documentation |
|---|---|
| M6–M7 | [Purchase-Intent Modeling](docs/modelling/M6_M7_Purchase_Intent_Model.md) |
| M8 | [Customer Behavioral Segmentation](docs/modelling/M8_Customer_Behavioral_Segmentation.md) |
| M9 | [Product Recommendation Baseline](docs/modelling/M9_Product_Recommendation_Baseline.md) |
| M10 | [Sequential Recommendation](docs/modelling/M10_Sequential_Recommendation.md) |
| M11 | [Hybrid Recommendation Intelligence](docs/modelling/M11_Hybrid_Recommendation_Intelligence.md) |
| M12 | [Standardized Recommendation Evaluation](docs/modelling/M12_Standardized_Recommendation_Evaluation.md) |
| M13 | [Multi-Product Recommendation Intelligence](docs/modelling/M13_Multi_Product_Recommendation_Intelligence.md) |
| M14 | [Context-Aware Recommendation Evaluation](docs/modelling/M14_Context_Aware_Recommendation_Evaluation.md) |

---

## 14. Project Status

The project has established:

- Large-scale clickstream ingestion and processing in Databricks.
- Bronze, Silver, and Gold data layers.
- Customer journey and funnel analytics.
- Purchase-intent modeling and MLflow tracking.
- Full-population customer behavioral segmentation.
- Multiple product recommendation strategies.
- Standardized and context-aware offline recommendation evaluation.
- An interactive Streamlit dashboard connected to Databricks.
- Dockerized dashboard deployment with automated health checks.

**The result is an integrated e-commerce intelligence platform combining distributed data engineering, behavioral machine learning, recommendation evaluation, and business-facing analytics.**