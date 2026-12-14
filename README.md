# End-to-End E-Commerce Revenue & Supply Chain Intelligence System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![SQLite](https://img.shields.io/badge/SQLite-Relational%20DB-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Engine-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Matplotlib & Seaborn](https://img.shields.io/badge/Seaborn%20%7C%20Matplotlib-Visualizations-4B8BBE?style=for-the-badge)](https://seaborn.pydata.org/)
[![Google Gemini API](https://img.shields.io/badge/Google%20Gemini-GenAI%20Classifier-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

---

## Executive Summary & Business Problem

High-growth e-commerce marketplaces frequently suffer from **silent revenue leakage**: high-value customers quietly churn after a single poor fulfillment experience, regional freight imbalances erode unit economics, and thousands of unstructured negative reviews go unread without systematic root-cause attribution.

Built on the **Brazilian E-Commerce Public Dataset by Olist** (9 relational tables, ~100,000 orders, and **~1.5M+ total records** across customers, geolocation, order items, payments, reviews, products, and sellers), this project implements a full-stack **Revenue & Supply Chain Intelligence System**. It unifies relational data engineering, SQL window-function analytics, behavioral RFM segmentation, statistical logistics modeling, and **Google Gemini LLM** classification into a single reproducible operations command center.

---

## Data Pipeline & System Architecture

```text
+-----------------------------------------------------------------------------------+
|                        OPERATIONS INTELLIGENCE ARCHITECTURE                       |
+-----------------------------------------------------------------------------------+

  [ 9 Raw Olist CSVs ]  (~1.5M+ rows: Orders, Items, Payments, Reviews, Geo, etc.)
           |
           v
  +-------------------------------------------------------------------------------+
  | 1. RELATIONAL DATA ENGINEERING  (load_olist_to_sqlite.py)                     |
  |    - Automated schema normalization & column sanitization                     |
  |    - Compiles unified local SQLite warehouse: olist_ecommerce.db              |
  +-------------------------------------------------------------------------------+
           |
           +-----------------------------------+-----------------------------------+
           |                                   |                                   |
           v                                   v                                   v
  +-------------------------+     +-------------------------+     +-------------------------+
  | 2. SQL ANALYTICAL VIEWS |     | 3. PYTHON RFM & EDA     |     | 4. GEMINI GENAI ENGINE  |
  | (01_SQL_Queries/)       |     | (02_Python_EDA/)        |     | (03_GenAI_Script/)      |
  | - MoM Revenue (LAG/CTE) |     | - Quartile R/F/M Scores |     | - Queries Score <= 2    |
  | - Delivery SLA Deltas   |     | - 7 Customer Segments   |     | - Batch JSON Prompting  |
  | - Seller Pareto 80/20   |     | - Freight & Lag Stats   |     | - 5 Root-Cause Labels   |
  +-------------------------+     +-------------------------+     +-------------------------+
           |                                   |                                   |
           +-----------------------------------+-----------------------------------+
                                               |
                                               v
  +-------------------------------------------------------------------------------+
  | 5. DIAGNOSTIC CHARTS & ACTIONABLE OUTPUTS                                     |
  |    - images/*.png  (Correlation Heatmaps, RFM GMV, Freight Outliers, GenAI)   |
  |    - data/ai_classified_reviews.csv  (Enriched critical feedback dataset)      |
  +-------------------------------------------------------------------------------+
```

---

## Core Engineering & Analytical Highlights

### 1. Relational Data Engineering (`load_olist_to_sqlite.py`)
- Dynamically discovers all 9 Olist CSV datasets in `data/`, normalizes column identifiers (`clean_column_name`), and ingests them into a relational SQLite database (`olist_ecommerce.db`) for high-speed analytical querying.

### 2. Advanced SQL Analytics (`01_SQL_Queries/01_Advanced_SQL_Analysis.ipynb`)
- **Month-over-Month (MoM) Revenue Velocity**: Uses Common Table Expressions (CTEs) and `LAG()` window functions to track marketplace GMV acceleration and seasonal spikes.
- **Delivery SLA Sensitivity**: Joins `olist_orders_dataset` with `olist_order_reviews_dataset` using `JULIANDAY()` arithmetic to quantify review score decay per day of delivery delay.
- **Pareto 80/20 Seller Concentration**: Applies cumulative distribution windowing across `olist_order_items_dataset` to isolate top-decile seller revenue share.

### 3. RFM Customer Segmentation & Statistical EDA (`02_Python_EDA/`)
- **RFM Scoring Engine (`01_RFM_Segmentation.ipynb`)**: Computes **Recency** (days since last delivered order), **Frequency** (distinct order count), and **Monetary** (total payment value) per `customer_unique_id`, assigning quartile scores (`1–4`) and mapping customers into 7 actionable tiers (`Champions`, `Loyal Customers`, `Potential Loyalists`, `At Risk`, `Need Attention`, `Promising`, `Lost`).
- **Business Visualizations (`02_Business_Visualizations.ipynb`)**: Generates executive-ready Seaborn/Matplotlib diagnostics covering delay-rating correlations, segment GMV concentration, and category-level freight cost outliers.

### 4. GenAI Review Root-Cause Classifier (`03_GenAI_Script/review_classifier.py`)
- Connects directly to `olist_ecommerce.db`, extracts critical negative feedback (`review_score <= 2 AND review_comment_message IS NOT NULL`), and authenticates via `GEMINI_API_KEY` from `.env`.
- Uses structured batch JSON prompting (with single-item retry fallback and category normalization) to classify unstructured Portuguese reviews into **5 mutually exclusive root causes**: `Late Delivery`, `Damaged Product`, `Wrong Item`, `Customer Service`, and `Other`.
- Persists the enriched output to `data/ai_classified_reviews.csv`.

---

## Key Analytical Findings

| Analytical Domain | Metric / Finding | Business Impact & Strategic Action |
| :--- | :--- | :--- |
| **Customer Retention (RFM)** | **`At-Risk` customers control 39.0% of total GMV** | High historical spenders have lapsed (180–360+ days inactive). Reallocate acquisition spend toward automated win-back campaigns. |
| **GenAI Review Diagnostics** | **`Late Delivery` drives 42.0% (21/50) of 1–2★ reviews** | Logistics delays—not product quality—are the #1 driver of critical dissatisfaction. Enforce carrier SLAs & proactive delay alerts. |
| **Fulfillment & Packaging** | **`Wrong Item` (16%) + `Damaged Product` (16%) = 32%** | Nearly one-third of critical reviews stem from merchant picking errors or poor transit packaging. |
| **Support Responsiveness** | **`Customer Service` accounts for 14.0% of 1–2★ reviews** | Unanswered refund and cancellation requests compound shipping delays into permanent churn. |
| **Marketplace Concentration** | **Top 10% of sellers generate >65% of total GMV** | Strong Pareto skew; operational disruptions among top-tier merchants create outsized platform revenue risk. |
| **Delivery SLA Threshold** | **1–2 day delay drops ratings from ~4.6★ to ~1.5–1.8★** | Last-mile carrier variance creates an immediate satisfaction cliff once the estimated delivery date is breached. |

---

## Embedded Visual Charts

### 1. Delivery Delay vs. Customer Satisfaction Heatmap
![Delivery Delay vs. Customer Satisfaction Heatmap](images/heatmap_delay_reviews.png)

### 2. GMV Distribution Across RFM Customer Segments
![RFM Customer Segment GMV Distribution](images/rfm_gmv_distribution.png)

### 3. Freight Cost Outliers Across Top 5 Selling Categories
![Freight Cost Outliers Boxplot](images/freight_outliers_boxplot.png)

### 4. GenAI Root-Cause Breakdown of Critical Reviews (1–2★)
![GenAI Root-Cause Distribution](images/genai_root_cause_distribution.png)

---

## Local Setup & Execution Runbook

### 1. Clone the Repository & Create Virtual Environment
```bash
git clone https://github.com/swaraj243/ecommerce-revenue-supply-chain-intelligence.git
cd ecommerce-revenue-supply-chain-intelligence

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file from the provided template and add your Google Gemini API key:
```bash
cp .env.example .env
# Edit .env and set:
# GEMINI_API_KEY=your_actual_gemini_api_key
```

### 4. Execute the Pipeline in Order
1. **Place Raw Olist CSVs** in `data/` (downloaded from the [Olist Kaggle Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — excluded from Git due to GitHub file size limits).
2. **Build the SQLite Warehouse**:
   ```bash
   python load_olist_to_sqlite.py
   ```
3. **Run SQL & Python EDA Notebooks**:
   ```bash
   jupyter notebook
   ```
   - Execute `01_SQL_Queries/01_Advanced_SQL_Analysis.ipynb`
   - Execute `02_Python_EDA/01_RFM_Segmentation.ipynb`
   - Execute `02_Python_EDA/02_Business_Visualizations.ipynb`
4. **Run the GenAI Review Classifier**:
   ```bash
   python 03_GenAI_Script/review_classifier.py
   ```

---

## Repository Structure

```text
ecommerce-revenue-supply-chain-intelligence/
├── 01_SQL_Queries/
│   └── 01_Advanced_SQL_Analysis.ipynb       # MoM revenue, delivery delay & Pareto SQL queries
├── 02_Python_EDA/
│   ├── 01_RFM_Segmentation.ipynb            # RFM scoring, segmentation & retention actions
│   └── 02_Business_Visualizations.ipynb     # Statistical heatmaps, GMV & freight boxplots
├── 03_GenAI_Script/
│   └── review_classifier.py                 # Google Gemini LLM negative review classifier
├── data/
│   └── ai_classified_reviews.csv            # Classified 1-2★ reviews with ai_root_cause
├── images/
│   ├── freight_outliers_boxplot.png         # Category freight cost outlier distribution
│   ├── genai_root_cause_distribution.png    # GenAI root-cause classification breakdown
│   ├── heatmap_delay_reviews.png            # Delivery delay vs. review score correlation
│   └── rfm_gmv_distribution.png             # GMV distribution across RFM segments
├── .env.example                             # Environment variable template (GEMINI_API_KEY)
├── .gitignore                               # Excludes .env, *.db, raw >50MB CSVs, caches
├── load_olist_to_sqlite.py                  # Automated CSV-to-SQLite ingestion script
├── requirements.txt                         # Pinned Python dependencies
└── README.md                                # Project architecture & intelligence report
```
