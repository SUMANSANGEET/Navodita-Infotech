<img width="1440" height="3586" alt="image" src="https://github.com/user-attachments/assets/a9ae229f-22bb-4af7-9b24-e448ce067048" /># Navodita-Infotech
A hands-on data analytics portfolio covering the full spectrum — from clustering 12K customers and forecasting revenue, to mining product associations, analysing brand sentiment, and building interactive BI dashboards. Python · ML · Power BI.

# 📊 Data Analytics Portfolio

> End-to-end analytics projects spanning customer intelligence, revenue forecasting, market basket analysis, NLP sentiment analysis, and interactive BI dashboards — built with Python and industry-standard tooling.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=flat&logo=plotly&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?style=flat&logo=powerbi&logoColor=black)

---

## 📁 Projects at a Glance

| # | Project | Key Techniques | Dataset Size |
|---|---------|---------------|-------------|
| 1 | [Customer Segmentation Analysis](#1--customer-segmentation-analysis) | K-Means, RFM scoring, PCA | 12,840 customers · 58K transactions |
| 2 | [Sales & Revenue Forecasting](#2--sales--revenue-forecasting) | SARIMA, XGBoost, Random Forest | 4 years monthly data |
| 3 | [Market Basket Analysis](#3--market-basket-analysis) | Apriori, FP-Growth, NetworkX | 25,000 transactions |
| 4 | [Sentiment Analysis for Social Media](#4--sentiment-analysis-for-social-media) | VADER, TextBlob, DistilBERT | Multi-platform social data |
| 5 | [Data Visualization Dashboard](#5--data-visualization-dashboard) | Plotly, KPI cards, Power BI | Business BI metrics |

---

## 1 · Customer Segmentation Analysis

**File:** `PROJECT_1_Customer_Segmentation_Analysis.ipynb`

Simulates 12,840 customers and 58,000 transactions across two years, then segments them into seven behavioural groups using RFM scoring and K-Means clustering. Includes interactive widgets to explore each segment and an auto-generated executive summary report.

**What's covered:**
- Synthetic customer & transaction data generation (2-year horizon)
- RFM (Recency · Frequency · Monetary) feature engineering
- Optimal cluster selection via Silhouette analysis
- PCA visualisation of customer clusters in 2D
- Segment profiling: Champions, Loyal Customers, At-Risk, Hibernating, Lost, and more
- Targeted marketing recommendations per segment
- Interactive dropdown explorer (ipywidgets)
- Executive summary export

**Tech stack:** `pandas` · `numpy` · `scikit-learn` (KMeans, PCA, StandardScaler) · `plotly` · `seaborn` · `scipy` · `ipywidgets`

---

## 2 · Sales & Revenue Forecasting

**File:** `PROJECT_2_Sales_and_Revenue_Forecasting.ipynb`

Generates four years of monthly sales data with realistic trend, seasonality, COVID shock effects, and marketing lift. Benchmarks four forecasting models and delivers future projections with confidence bands and a live scenario planner.

**What's covered:**
- Synthetic sales data with trend, seasonality, noise, and external factors (marketing spend, market index, competitor pricing)
- Exploratory data analysis with interactive Plotly charts
- Feature engineering: lag features, rolling statistics, calendar features
- Model development & comparison:
  - Linear Regression / Ridge Regression
  - Random Forest Regressor
  - Gradient Boosting / XGBoost
  - SARIMA (Seasonal AutoRegressive Integrated Moving Average)
- Time-series cross-validation (TimeSeriesSplit)
- Evaluation: MAE, RMSE, MAPE across all models
- Future projections with confidence intervals
- Interactive scenario planning widget

**Tech stack:** `pandas` · `numpy` · `scikit-learn` · `statsmodels` (SARIMAX) · `plotly` · `ipywidgets`

---

## 3 · Market Basket Analysis

**File:** `PROJECT_3_Market_Basket_Analysis.ipynb`

Mines 25,000 grocery/retail transactions for product affinity patterns. Extracts association rules and visualises them via network graphs and heatmaps. Powers a real-time product recommendation engine ready for merchandising teams.

**What's covered:**
- Synthetic retail transaction data with seasonal and day-of-week effects
- Item frequency analysis & co-occurrence matrix
- Apriori algorithm for frequent itemset mining
- FP-Growth as an efficient alternative
- Association rule extraction: Support, Confidence, Lift, Leverage, Conviction
- Visualisations: scatter plots, heatmaps, interactive network graph (NetworkX)
- Real-time product recommendation engine widget
- Product placement opportunity analysis using lift scores
- Actionable insights export for merchandising

**Tech stack:** `pandas` · `numpy` · `mlxtend` (Apriori, FP-Growth, TransactionEncoder) · `networkx` · `plotly` · `seaborn` · `ipywidgets`

---

## 4 · Sentiment Analysis for Social Media

**File:** `PROJECT_4_Sentiment_Analysis_for_Social_Media.ipynb`

Builds a synthetic multi-platform social media dataset (Twitter/X, Reddit, Instagram, LinkedIn) and runs three NLP sentiment engines side-by-side. Delivers a brand reputation dashboard with trend monitoring and anomaly detection.

**What's covered:**
- Realistic social media dataset with platform, demographic, and topic metadata
- Three sentiment engines benchmarked in parallel:
  - **TextBlob** — lexicon-based polarity and subjectivity
  - **VADER** — rule-based, optimised for social media language
  - **DistilBERT** — transformer-based deep learning model
- Word cloud, emoji analysis, and hashtag trend tracking
- TF-IDF feature extraction + Logistic Regression / Naïve Bayes classifiers
- Brand reputation dashboard with real-time monitoring simulation
- Sentiment trend tracking with anomaly detection (Savitzky-Golay smoothing)
- Platform-wise, demographic-wise, and topic-wise breakdowns
- Custom text scorer widget — score any text live
- Labelled dataset and executive summary export

**Tech stack:** `pandas` · `numpy` · `nltk` · `textblob` · `vaderSentiment` · `scikit-learn` · `wordcloud` · `emoji` · `plotly` · `scipy` · `tqdm` · `ipywidgets`

---

## 5 · Data Visualization Dashboard

**File:** `PROJECT_5_Data_Visualization_Dashboard.ipynb`
**Power BI:** `My_first_Powerbi_dashboard.pbix`

An interactive business intelligence dashboard presenting KPI summaries, monthly trends, regional breakdowns, product performance, and a conversion funnel. Accompanied by a fully designed Power BI report.

**What's covered:**
- KPI summary cards: $12M revenue (+17%), 9,263 new customers (+14%), 2.8% churn, $147 AOV
- Monthly revenue vs. orders trend with dual-axis Plotly chart (quarter filter)
- Regional sales breakdown: North America, Europe, APAC, LatAm
- Product performance table: revenue, units sold, and margin % per product
- Traffic source donut chart: Organic, Paid Ads, Referral, Direct, Social
- Conversion funnel: 100K visitors → 76K leads → 53K prospects → 35K trials → 23K customers
- Interactive quarter selector widget
- Power BI companion dashboard (`.pbix`)

**Tech stack:** `pandas` · `numpy` · `plotly` · `ipywidgets` · Power BI Desktop

---

## 🚀 Quick Start

### 1 · Clone the repository

```bash
git clone https://github.com/your-username/data-analytics-portfolio.git
cd data-analytics-portfolio
```

### 2 · Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3 · Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn plotly ipywidgets \
            mlxtend networkx scipy statsmodels textblob vaderSentiment \
            wordcloud nltk emoji tqdm
```

### 4 · Launch Jupyter

```bash
jupyter notebook
```

Open any `PROJECT_*.ipynb` and run cells top-to-bottom with `Shift + Enter`.

### 5 · Open the Power BI dashboard

Open `My_first_Powerbi_dashboard.pbix` in [Power BI Desktop](https://powerbi.microsoft.com/desktop/) (free download).

> **Note:** Each notebook is fully self-contained — it generates its own synthetic dataset at runtime. No external data files or database connections are required.

---

## 🛠 Tech Stack

| Category | Libraries / Tools |
|----------|------------------|
| Data wrangling | `pandas`, `numpy` |
| Machine learning | `scikit-learn`, `statsmodels`, `mlxtend` |
| NLP | `nltk`, `textblob`, `vaderSentiment`, `wordcloud` |
| Visualisation | `plotly`, `matplotlib`, `seaborn`, `networkx` |
| Interactivity | `ipywidgets` |
| BI / Reporting | Power BI Desktop |
| Environment | Python 3.10+ · Jupyter Notebook |

---

## 📂 Repository Structure

```
data-analytics-portfolio/
├── PROJECT_1_Customer_Segmentation_Analysis.ipynb
├── PROJECT_2_Sales_and_Revenue_Forecasting.ipynb
├── PROJECT_3_Market_Basket_Analysis.ipynb
├── PROJECT_4_Sentiment_Analysis_for_Social_Media.ipynb
├── PROJECT_5_Data_Visualization_Dashboard.ipynb
├── My_first_Powerbi_dashboard.pbix
└── README.md
```

---

## 📌 Notes

- All datasets are **synthetically generated** — no real user data is used.
- Projects are designed to run independently with no shared dependencies between notebooks.
- Interactive widgets require a live Jupyter kernel (they will not render on GitHub's static notebook viewer — use [nbviewer](https://nbviewer.org/) or run locally).

---

*Built as part of a Data Analytics Internship. Feedback and contributions are welcome — feel free to open an issue or pull request.*
