# 📡 SentimentIQ — Social Media Sentiment Analysis App

A production-ready Streamlit dashboard for social media sentiment analysis,
brand reputation monitoring, and trend tracking.

## Features

| Tab | What it does |
|---|---|
| 📊 Overview | KPI cards, sentiment split, by platform/region/topic/age |
| 📈 Trends | Monthly trend lines, day-of-week analysis, spike alerts |
| 🏷️ Brand Monitor | Net score table, brand trend comparison, top posts |
| 🔍 Live Scorer | Score any text with VADER + TextBlob + ML model in real-time |
| ☁️ Word Clouds | Word clouds + TF-IDF key phrases + hashtag analysis |
| 🗃️ Data Explorer | Searchable table, engagement charts, CSV download |

## Quick Start (Local)

```bash
# 1. Clone / download the files
# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

App opens at → http://localhost:8501

---

## Deploy to Streamlit Cloud (Free)

1. Push files to a **GitHub repo** (keep `app.py`, `requirements.txt`, `.streamlit/config.toml`)
2. Go to → https://share.streamlit.io
3. Click **"New app"** → connect your GitHub repo
4. Set **Main file path** to `app.py`
5. Click **Deploy** — live in ~2 minutes ✅

---

## Deploy to Hugging Face Spaces (Free)

1. Create a new Space at https://huggingface.co/spaces
2. Choose **Streamlit** as the SDK
3. Upload `app.py`, `requirements.txt`, and `.streamlit/config.toml`
4. Space auto-deploys on every push ✅

---

## Deploy to Railway / Render

Add a `Procfile`:
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

---

## File Structure

```
sentiment_app/
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← Python dependencies
├── .streamlit/
│   └── config.toml         ← Dark theme + server config
└── README.md
```

## Sidebar Filters

- **Brand** — TechNova / FreshBrew / FitLife
- **Platform** — Twitter/X, Reddit, Instagram, LinkedIn
- **Topic** — product_quality, customer_service, pricing, delivery, new_release
- **Sentiment** — positive / neutral / negative
- **Date Range** — month slider across 12 months
- **Scoring Engine** — switch between ML Classifier, VADER, TextBlob

## Bringing in Real Data

Replace the `generate_data()` function in `app.py` with a CSV loader:

```python
@st.cache_data
def load_real_data(path="my_posts.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    # ensure columns: text, brand, platform, topic, date, likes, shares, comments
    return df
```

Your CSV needs at minimum: `text`, `date`, `brand`, `platform`
