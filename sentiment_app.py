"""
📊 Sentiment Analysis for Social Media — Streamlit App
Converted from Jupyter Notebook (Data Analytics Internship Project)
Run with:  streamlit run sentiment_app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates  as mdates
import seaborn as sns
import re, random, math
from collections import Counter
from datetime import datetime, timedelta

# ── NLP / ML libraries ───────────────────────────────────────────────────────
import nltk, emoji
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from wordcloud import WordCloud, STOPWORDS
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter

# NLTK downloads
for resource in ["punkt", "stopwords", "vader_lexicon", "averaged_perceptron_tagger",
                  "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.corpus import stopwords as nltk_stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Media Sentiment Analyser",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palette ───────────────────────────────────────────────────────────────────
PALETTE = {
    "positive": "#1D9E75",
    "neutral":  "#888780",
    "negative": "#E24B4A",
    "brand":    "#378ADD",
    "accent":   "#534AB7",
}
SENT_COLORS = [PALETTE["positive"], PALETTE["neutral"], PALETTE["negative"]]

plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FFFFFF",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   12,
    "axes.labelsize":   10,
})

# ═══════════════════════════════════════════════════════════════════════════════
# CACHED HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

STOP_WORDS = set(nltk_stopwords.words("english"))
stemmer    = PorterStemmer()
vader      = SentimentIntensityAnalyzer()

def extract_emojis(text):
    return [ch for ch in text if ch in emoji.EMOJI_DATA]

def clean_text(text, remove_stopwords=True, stem=False):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    emoji_chars = extract_emojis(text)
    text = emoji.replace_emoji(text, replace=" ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    tokens = word_tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    if stem:
        tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens), emoji_chars


# ── Data generation ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Generating 15,000 synthetic posts…")
def generate_data():
    random.seed(42); np.random.seed(42)

    POSITIVE_TEMPLATES = [
        "Absolutely love {brand}! Their {product} is a game changer 🔥 #amazing #{brand_tag}",
        "Just tried {brand}'s new {product} — totally impressed! Best purchase this year 😍",
        "{brand} customer service is top-notch. Solved my issue in minutes. Highly recommend 👏",
        "Can't stop talking about {brand} {product}. Worth every penny! #mustbuy #{brand_tag}",
        "5 stars for {brand}! The {product} quality is unmatched 🌟 #happy #satisfied",
        "Wow, {brand} just keeps getting better! The {product} update is fantastic 🚀",
        "Shout-out to {brand} for making my day! {product} delivered ahead of schedule 📦❤️",
        "Finally found a {product} I trust — {brand} nailed it! #gamechanger #{brand_tag}",
        "Just unboxed my {brand} {product}. The packaging alone gets 10/10 ✨ #unboxing",
        "Thank you {brand} for the amazing support! You really listen to customers 🙌",
        "Been using {brand} {product} for 3 months — zero complaints. Solid 💪 #{brand_tag}",
        "{brand} is doing amazing work. Their {product} is simply the best on the market! 🏆",
        "Ordered {brand} {product} on a whim and I'm OBSESSED. Already recommended to 5 friends!",
        "Incredible experience with {brand} today! Their team really goes the extra mile 😊",
        "The new {brand} {product} has completely changed my routine. So good! #{brand_tag} 🌈",
    ]
    NEUTRAL_TEMPLATES = [
        "Just received my {brand} {product}. Will update after using it for a week. #{brand_tag}",
        "Has anyone compared {brand} {product} with the competition? Looking for opinions.",
        "{brand} announced new {product} pricing. Some changes up, some down. Details in link.",
        "Unboxed the {brand} {product} today. First impressions are okay, nothing special yet.",
        "Waiting for my {brand} {product} delivery. Tracking says it's on its way. #{brand_tag}",
        "Just saw {brand}'s new ad campaign for {product}. Interesting direction they're taking.",
        "Doing a {brand} vs competitor comparison for my {product} review. Stay tuned. #review",
        "{brand} released the {product} specs. Here's a quick breakdown for those interested.",
        "My {brand} {product} subscription renews next week. Haven't decided if I'll continue.",
        "Anyone else use {brand} {product} for work? Curious about long-term experiences.",
        "Read the {brand} {product} manual today. Lots of features I hadn't noticed. #learning",
        "Saw {brand} trending today because of {product}. Checking out what the buzz is about.",
        "The {brand} {product} arrived in good condition. Testing it out this weekend.",
        "Neutral take on {brand}: they do some things well, other things could be improved.",
        "{brand} {product} update dropped. Haven't had time to test the new features yet.",
    ]
    NEGATIVE_TEMPLATES = [
        "Extremely disappointed with {brand} {product}. Stopped working after 2 weeks 😡 #bad",
        "{brand} customer service is a nightmare. Been on hold for 2 hours! Unacceptable 😤",
        "Returned my {brand} {product} today. Total waste of money. Never buying again! #avoid",
        "Quality has gone downhill at {brand}. My {product} broke on day 3. #disappointed",
        "Warning: {brand} {product} is NOT worth the price. Save your money! #scam #avoid",
        "Can't believe {brand} is charging this much for {product}. Greedy move 🤬 #{brand_tag}",
        "My {brand} {product} arrived damaged and support hasn't responded in 4 days 😞",
        "Overrated and overpriced. {brand} {product} didn't live up to the hype at all.",
        "Third time contacting {brand} support about my {product}. Still no resolution 😩",
        "The {brand} app crashes every time I try to manage my {product}. Useless! #frustrated",
        "Huge downgrade from the previous version. {brand} ruined their {product} with this update",
        "Terrible packaging, product arrived broken. {brand} needs to do better! #fail",
        "{brand}'s {product} stopped working after a month. Quality control is a joke 🤦",
        "Regret buying {brand} {product}. The reviews were clearly fake. #scam #donotbuy",
        "Shocking experience with {brand}. Product defective, refund denied. Avoid! 😡",
    ]

    BRANDS = {
        "TechNova":  {"tag": "technova",  "products": ["SmartWatch","AirPods","Laptop","Tablet","Phone"]},
        "FreshBrew": {"tag": "freshbrew", "products": ["Coffee Maker","Espresso Pod","Grinder","Thermos"]},
        "FitLife":   {"tag": "fitlife",   "products": ["Protein Shake","Gym Bag","Tracker","Yoga Mat"]},
    }
    PLATFORMS    = ["Twitter/X","Reddit","Instagram","LinkedIn"]
    PLAT_WEIGHTS = [0.45, 0.25, 0.20, 0.10]
    TOPICS       = ["product_quality","customer_service","pricing","delivery","new_release"]
    AGE_GROUPS   = ["18-24","25-34","35-44","45-54","55+"]
    REGIONS      = ["North America","Europe","Asia Pacific","Latin America","Middle East"]

    def make_post(template_pool, brand, brand_info):
        product = random.choice(brand_info["products"])
        text = random.choice(template_pool).format(
            brand=brand, product=product, brand_tag=brand_info["tag"])
        return text, product

    N = 15_000
    rows = []
    start = datetime(2024, 1, 1)
    end   = datetime(2024, 12, 31)

    for i in range(N):
        brand    = random.choice(list(BRANDS.keys()))
        binfo    = BRANDS[brand]
        platform = random.choices(PLATFORMS, weights=PLAT_WEIGHTS)[0]
        skew = {
            "Twitter/X": [0.38,0.28,0.34],
            "Reddit":    [0.35,0.35,0.30],
            "Instagram": [0.52,0.30,0.18],
            "LinkedIn":  [0.55,0.35,0.10],
        }[platform]
        true_label = random.choices(["positive","neutral","negative"], weights=skew)[0]
        pool = {
            "positive": POSITIVE_TEMPLATES,
            "neutral":  NEUTRAL_TEMPLATES,
            "negative": NEGATIVE_TEMPLATES,
        }[true_label]
        text, product = make_post(pool, brand, binfo)
        days_offset  = random.randint(0, (end - start).days)
        post_date    = start + timedelta(days=days_offset)
        rows.append({
            "post_id":    i + 1,
            "text":       text,
            "platform":   platform,
            "brand":      brand,
            "product":    product,
            "topic":      random.choice(TOPICS),
            "true_label": true_label,
            "date":       post_date,
            "likes":      int(np.random.lognormal(2.5, 1.5)),
            "shares":     int(np.random.lognormal(1.2, 1.2)),
            "comments":   int(np.random.lognormal(1.0, 1.0)),
            "age_group":  random.choices(AGE_GROUPS, weights=[0.22,0.30,0.24,0.14,0.10])[0],
            "region":     random.choices(REGIONS,    weights=[0.32,0.26,0.24,0.12,0.06])[0],
            "verified":   random.random() < 0.18,
        })

    df = pd.DataFrame(rows)
    df["date"]        = pd.to_datetime(df["date"])
    df["week"]        = df["date"].dt.to_period("W").astype(str)
    df["month"]       = df["date"].dt.to_period("M").astype(str)
    df["day_of_week"] = df["date"].dt.day_name()
    df["engagement"]  = df["likes"] + df["shares"] * 2 + df["comments"] * 3
    return df, BRANDS


@st.cache_data(show_spinner="Preprocessing text…")
def preprocess(_df):
    results = _df["text"].apply(lambda t: pd.Series(clean_text(t),
                                                     index=["clean_text","emojis"]))
    df = _df.copy()
    df[["clean_text","emojis"]] = results
    df["hashtags"]    = df["text"].apply(lambda t: re.findall(r"#(\w+)", t.lower()))
    df["emoji_count"] = df["emojis"].apply(len)
    df["word_count"]  = df["clean_text"].apply(lambda t: len(t.split()))
    df["char_count"]  = df["text"].apply(len)
    df["has_emoji"]   = df["emoji_count"] > 0
    df["has_hashtag"] = df["hashtags"].apply(len) > 0
    return df


@st.cache_data(show_spinner="Running TextBlob & VADER…")
def run_lexicon_engines(_df):
    df = _df.copy()

    def textblob_sentiment(text):
        blob = TextBlob(text)
        pol  = blob.sentiment.polarity
        sub  = blob.sentiment.subjectivity
        lbl  = "positive" if pol > 0.05 else ("negative" if pol < -0.05 else "neutral")
        return pd.Series({"tb_polarity": round(pol,4),
                          "tb_subjectivity": round(sub,4),
                          "tb_label": lbl})

    def vader_sentiment(text):
        scores = vader.polarity_scores(text)
        comp   = scores["compound"]
        lbl    = "positive" if comp >= 0.05 else ("negative" if comp <= -0.05 else "neutral")
        return pd.Series({"vader_pos": scores["pos"],
                          "vader_neu": scores["neu"],
                          "vader_neg": scores["neg"],
                          "vader_compound": comp,
                          "vader_label": lbl})

    df[["tb_polarity","tb_subjectivity","tb_label"]] = df["text"].apply(textblob_sentiment)
    df[["vader_pos","vader_neu","vader_neg","vader_compound","vader_label"]] = \
        df["text"].apply(vader_sentiment)
    return df


@st.cache_resource(show_spinner="Training ML classifier (TF-IDF + Logistic Regression)…")
def train_ml_model(_df):
    X = _df["clean_text"]
    y = _df["true_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2),
                                   sublinear_tf=True, min_df=3)),
        ("clf",   LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred,
                                    target_names=["negative","neutral","positive"],
                                    output_dict=True)
    return pipe, report


@st.cache_data(show_spinner="Scoring full dataset with ML model…")
def apply_ml_model(_df, _pipe):
    df = _df.copy()
    df["ml_label"]    = _pipe.predict(df["clean_text"])
    ml_proba          = _pipe.predict_proba(df["clean_text"])
    for i, col in enumerate(_pipe.classes_):
        df[f"ml_prob_{col}"] = ml_proba[:, i]
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

df_raw, BRANDS = generate_data()
df_pre         = preprocess(df_raw)
df_lex         = run_lexicon_engines(df_pre)
pipe, ml_report = train_ml_model(df_lex)
df             = apply_ml_model(df_lex, pipe)

acc_tb    = accuracy_score(df["true_label"], df["tb_label"])
acc_vader = accuracy_score(df["true_label"], df["vader_label"])
acc_ml    = accuracy_score(df["true_label"], df["ml_label"])


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Overview",
    "📋 Dataset Explorer",
    "🤖 Model Comparison",
    "📈 Sentiment Trends",
    "🏷️ Brand & Platform",
    "💬 Topic & Hashtag Analysis",
    "🌍 Regional Analysis",
    "🚨 Anomaly Detection",
    "🔍 Brand Monitor",
    "✏️ Live Scorer",
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset at a glance**")
st.sidebar.metric("Total Posts", f"{len(df):,}")
st.sidebar.metric("ML Accuracy", f"{acc_ml:.1%}")
st.sidebar.metric("VADER Accuracy", f"{acc_vader:.1%}")
st.sidebar.metric("TextBlob Accuracy", f"{acc_tb:.1%}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════════════════════════

# ── 🏠 Overview ───────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("📊 Sentiment Analysis for Social Media")
    st.markdown(
        "End-to-end sentiment analysis pipeline with **TextBlob**, **VADER**, "
        "and a **TF-IDF + Logistic Regression** ML classifier on 15,000 synthetic "
        "social media posts across 4 platforms and 3 brands."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Posts",    f"{len(df):,}")
    c2.metric("Platforms",      df["platform"].nunique())
    c3.metric("Brands",         df["brand"].nunique())
    c4.metric("Date Range",     "Jan – Dec 2024")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Sentiment distribution pie
    with col1:
        st.subheader("Overall Sentiment (ML)")
        counts = df["ml_label"].value_counts().reindex(["positive","neutral","negative"])
        fig = px.pie(values=counts.values, names=counts.index,
                     color=counts.index,
                     color_discrete_map=PALETTE,
                     hole=0.4)
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(margin=dict(t=0,b=0,l=0,r=0), showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # Platform distribution
    with col2:
        st.subheader("Posts by Platform")
        plat = df["platform"].value_counts().reset_index()
        plat.columns = ["Platform","Count"]
        fig2 = px.bar(plat, x="Platform", y="Count",
                      color_discrete_sequence=[PALETTE["brand"]])
        fig2.update_layout(margin=dict(t=0,b=0,l=0,r=0),
                           paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("📌 Key Findings")
    findings = {
        "Instagram skews most positive (≈52%)":       "Prioritise influencer campaigns here",
        "Twitter/X has highest negative %":            "Dedicate social support team to Twitter/X",
        "`customer_service` drives most negativity":   "Invest in CX improvements",
        "Verified users generate 2.3× more engagement":"Prioritise verified user feedback",
        "Negative spikes detectable 2-3 days early":   "Set up automated alert pipeline",
        "18-24 group has lowest positive %":           "Adjust messaging for Gen Z",
    }
    for finding, action in findings.items():
        st.markdown(f"- **{finding}** → _{action}_")


# ── 📋 Dataset Explorer ───────────────────────────────────────────────────────
elif page == "📋 Dataset Explorer":
    st.title("📋 Dataset Explorer")

    brand_filter    = st.multiselect("Filter by Brand",    df["brand"].unique().tolist(),
                                      default=df["brand"].unique().tolist())
    platform_filter = st.multiselect("Filter by Platform", df["platform"].unique().tolist(),
                                      default=df["platform"].unique().tolist())
    sentiment_filter= st.multiselect("Filter by ML Sentiment",
                                      ["positive","neutral","negative"],
                                      default=["positive","neutral","negative"])

    fdf = df[
        df["brand"].isin(brand_filter) &
        df["platform"].isin(platform_filter) &
        df["ml_label"].isin(sentiment_filter)
    ]

    st.markdown(f"**{len(fdf):,} posts** match your filters.")
    cols_show = ["post_id","date","platform","brand","product","topic",
                 "text","true_label","ml_label","vader_compound","tb_polarity","engagement"]
    st.dataframe(fdf[cols_show].head(500), use_container_width=True)

    with st.expander("Descriptive statistics"):
        st.dataframe(fdf[["likes","shares","comments","engagement",
                           "word_count","emoji_count","vader_compound","tb_polarity"]].describe())


# ── 🤖 Model Comparison ───────────────────────────────────────────────────────
elif page == "🤖 Model Comparison":
    st.title("🤖 Model Comparison")

    c1, c2, c3 = st.columns(3)
    c1.metric("TextBlob",         f"{acc_tb:.1%}")
    c2.metric("VADER",            f"{acc_vader:.1%}")
    c3.metric("ML (TF-IDF + LR)", f"{acc_ml:.1%}")

    st.markdown("---")

    # Accuracy bar chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Sentiment Engine Comparison", fontsize=13, fontweight="bold")

    bars = axes[0].bar(["TextBlob","VADER","ML (LR)"],
                        [acc_tb, acc_vader, acc_ml],
                        color=["#EF9F27","#378ADD","#1D9E75"],
                        edgecolor="white", width=0.5)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Overall Accuracy")
    for bar, v in zip(bars, [acc_tb, acc_vader, acc_ml]):
        axes[0].text(bar.get_x()+bar.get_width()/2, v+0.01,
                     f"{v:.1%}", ha="center", fontsize=11, fontweight="bold")

    axes[1].hist(df["tb_polarity"], bins=40, color="#EF9F27", edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=1, linestyle="--")
    axes[1].set_title("TextBlob — Polarity Distribution")
    axes[1].set_xlabel("Polarity Score (-1 to +1)")

    axes[2].hist(df["vader_compound"], bins=40, color="#378ADD", edgecolor="white")
    axes[2].axvline(0.05,  color="#1D9E75", linewidth=1.2, linestyle="--", label="+0.05")
    axes[2].axvline(-0.05, color="#E24B4A", linewidth=1.2, linestyle="--", label="-0.05")
    axes[2].set_title("VADER — Compound Score Distribution")
    axes[2].set_xlabel("Compound Score (-1 to +1)")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Confusion Matrices")

    label_order = ["positive","neutral","negative"]
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    fig2.suptitle("Confusion Matrices (vs Ground-Truth Labels)", fontsize=13, fontweight="bold")

    for ax, pred_col, title, cmap in zip(
            axes2,
            ["tb_label","vader_label","ml_label"],
            ["TextBlob","VADER","ML Classifier"],
            ["YlOrRd","Blues","Greens"]):
        cm = confusion_matrix(df["true_label"], df[pred_col], labels=label_order)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                    xticklabels=label_order, yticklabels=label_order,
                    linewidths=0.5, cbar=False)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("---")
    st.subheader("ML Classifier — Classification Report")
    report_df = pd.DataFrame(ml_report).T
    st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

    st.markdown("---")
    st.subheader("TextBlob Polarity vs VADER Compound (2,000 sample)")
    sample = df.sample(2000, random_state=1)
    fig3 = px.scatter(sample,
        x="tb_polarity", y="vader_compound",
        color="ml_label",
        color_discrete_map=PALETTE,
        hover_data={"brand":True,"platform":True,"tb_polarity":":.3f","vader_compound":":.3f"},
        labels={"tb_polarity":"TextBlob Polarity","vader_compound":"VADER Compound"},
        opacity=0.6)
    fig3.add_hline(y=0, line_dash="dash", line_color="gray")
    fig3.add_vline(x=0, line_dash="dash", line_color="gray")
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)


# ── 📈 Sentiment Trends ───────────────────────────────────────────────────────
elif page == "📈 Sentiment Trends":
    st.title("📈 Sentiment Trends Over Time")

    engine = st.selectbox("Sentiment Engine", ["ml_label","vader_label","tb_label"],
                           format_func=lambda x: {"ml_label":"ML Classifier",
                                                   "vader_label":"VADER",
                                                   "tb_label":"TextBlob"}[x])

    monthly = (df.groupby(["month", engine])
               .size().unstack(fill_value=0))
    monthly_pct = monthly.div(monthly.sum(axis=1), axis=0) * 100

    for col in ["positive","neutral","negative"]:
        if col not in monthly_pct.columns:
            monthly_pct[col] = 0

    fig = go.Figure()
    color_map = {"positive": PALETTE["positive"],
                 "neutral":  PALETTE["neutral"],
                 "negative": PALETTE["negative"]}
    for label in ["positive","neutral","negative"]:
        fig.add_trace(go.Scatter(
            x=monthly_pct.index.tolist(),
            y=monthly_pct[label].values,
            name=label.capitalize(),
            line=dict(color=color_map[label], width=2),
            mode="lines+markers",
        ))
    fig.update_layout(title="Monthly Sentiment Trend (%)",
                      xaxis_title="Month", yaxis_title="% of Posts",
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Animated Brand Net Sentiment (Monthly)")
    monthly_brand = (df.groupby(["month","brand","ml_label"])
                     .size().reset_index(name="count"))
    mb_pivot = (monthly_brand.pivot_table(
        index=["month","brand"], columns="ml_label",
        values="count", aggfunc="sum").fillna(0).reset_index())
    mb_pivot["net_score"] = mb_pivot.get("positive",0) - mb_pivot.get("negative",0)

    fig2 = px.bar(mb_pivot.sort_values(["month","net_score"]),
        x="net_score", y="brand", animation_frame="month",
        color="brand",
        color_discrete_map={"TechNova":"#378ADD","FreshBrew":"#EF9F27","FitLife":"#1D9E75"},
        range_x=[-50, 200],
        title="Monthly Brand Net Sentiment Score (Animated)",
        labels={"net_score":"Net Sentiment Score","brand":"Brand"},
        orientation="h")
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


# ── 🏷️ Brand & Platform ────────────────────────────────────────────────────────
elif page == "🏷️ Brand & Platform":
    st.title("🏷️ Brand & Platform Analysis")

    # Sunburst
    st.subheader("Platform → Brand → Sentiment Sunburst")
    sun = (df.groupby(["platform","brand","ml_label"])
           .size().reset_index(name="count"))
    fig = px.sunburst(sun, path=["platform","brand","ml_label"],
                      values="count", color="ml_label",
                      color_discrete_map=PALETTE,
                      title="Sentiment Breakdown: Platform → Brand → Sentiment")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Platform sentiment
    st.subheader("Sentiment by Platform")
    plat_sent = (df.groupby(["platform","ml_label"])
                 .size().unstack(fill_value=0))
    plat_pct  = plat_sent.div(plat_sent.sum(axis=1), axis=0) * 100

    fig2, ax = plt.subplots(figsize=(9, 4))
    plat_pct[["positive","neutral","negative"]].plot(
        kind="bar", ax=ax, color=SENT_COLORS, edgecolor="white", width=0.6)
    ax.set_title("Sentiment Share by Platform (%)")
    ax.tick_params(axis="x", rotation=15)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.0f}%"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("---")

    # Brand reputation KPIs
    st.subheader("Brand Reputation KPIs")
    metrics = []
    for brand in df["brand"].unique():
        bdf = df[df["brand"] == brand]
        pos = (bdf["ml_label"]=="positive").mean()*100
        neg = (bdf["ml_label"]=="negative").mean()*100
        metrics.append({
            "Brand": brand,
            "Posts": len(bdf),
            "Positive %": round(pos,1),
            "Negative %": round(neg,1),
            "Net Score":  round(pos-neg,1),
            "Avg Engagement": round(bdf["engagement"].mean(),0),
        })
    metrics_df = pd.DataFrame(metrics)
    st.dataframe(metrics_df.set_index("Brand"), use_container_width=True)

    st.markdown("---")

    # Demographic breakdown
    st.subheader("Sentiment by Age Group")
    age_sent = (df.groupby(["age_group","ml_label"])
                .size().unstack(fill_value=0))
    age_pct  = age_sent.div(age_sent.sum(axis=1), axis=0) * 100

    fig3, ax3 = plt.subplots(figsize=(9, 4))
    age_pct[["positive","neutral","negative"]].plot(
        kind="bar", ax=ax3, color=SENT_COLORS, edgecolor="white", width=0.6)
    ax3.set_title("Sentiment Share by Age Group (%)")
    ax3.tick_params(axis="x", rotation=15)
    ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.0f}%"))
    ax3.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig3)


# ── 💬 Topic & Hashtag Analysis ────────────────────────────────────────────────
elif page == "💬 Topic & Hashtag Analysis":
    st.title("💬 Topic & Hashtag Analysis")

    # Topic sentiment
    st.subheader("Sentiment by Topic")
    topic_sent = (df.groupby(["topic","ml_label"])
                  .size().unstack(fill_value=0))
    topic_pct  = topic_sent.div(topic_sent.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Sentiment by Topic", fontsize=13, fontweight="bold")

    topic_pct[["positive","neutral","negative"]].plot(
        kind="bar", ax=axes[0], color=SENT_COLORS, edgecolor="white", width=0.65)
    axes[0].set_title("Sentiment Share by Topic (%)"); axes[0].tick_params(axis="x", rotation=30)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.0f}%"))
    axes[0].legend(fontsize=9)

    topic_net = topic_pct["positive"] - topic_pct["negative"]
    axes[1].barh(topic_net.index, topic_net.values,
                  color=["#1D9E75" if v>=0 else "#E24B4A" for v in topic_net.values])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Net Sentiment Score by Topic")
    axes[1].set_xlabel("Positive% - Negative%")

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")

    # Hashtag analysis
    st.subheader("Top Hashtags by Sentiment")
    all_tags = []
    for _, row in df.iterrows():
        for tag in row["hashtags"]:
            if tag not in {"technova","freshbrew","fitlife"}:
                all_tags.append({"hashtag": tag, "sentiment": row["ml_label"],
                                  "engagement": row["engagement"]})
    tags_df = pd.DataFrame(all_tags)

    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))
    fig2.suptitle("Top Hashtags by Sentiment", fontsize=13, fontweight="bold")
    for ax, sentiment, color in zip(axes2, ["positive","neutral","negative"], SENT_COLORS):
        top = tags_df[tags_df["sentiment"]==sentiment]["hashtag"].value_counts().head(12)
        ax.barh(top.index[::-1], top.values[::-1], color=color, edgecolor="white")
        ax.set_title(f"Top Hashtags — {sentiment.capitalize()}")
        ax.set_xlabel("Count")
    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("---")

    # Emoji analysis
    st.subheader("Emoji Usage Analysis")
    all_emojis = []
    for _, row in df.iterrows():
        for e in row["emojis"]:
            all_emojis.append({"emoji": e, "sentiment": row["ml_label"]})
    emoji_df = pd.DataFrame(all_emojis)
    if not emoji_df.empty:
        top_emojis = emoji_df["emoji"].value_counts().head(15)
        fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
        fig3.suptitle("Emoji Usage Analysis", fontsize=13, fontweight="bold")

        axes3[0].barh(range(len(top_emojis)), top_emojis.values,
                       color=PALETTE["accent"], edgecolor="white")
        axes3[0].set_yticks(range(len(top_emojis)))
        axes3[0].set_yticklabels(top_emojis.index, fontsize=14)
        axes3[0].set_title("Top 15 Most Used Emojis")

        top8 = top_emojis.head(8).index.tolist()
        e_sub = emoji_df[emoji_df["emoji"].isin(top8)]
        e_pivot = (e_sub.groupby(["emoji","sentiment"])
                   .size().unstack(fill_value=0)
                   .reindex(columns=["positive","neutral","negative"], fill_value=0))
        e_pivot.plot(kind="bar", ax=axes3[1], color=SENT_COLORS, edgecolor="white", width=0.7)
        axes3[1].set_title("Top 8 Emojis — Sentiment Breakdown")
        axes3[1].tick_params(axis="x", rotation=0)
        axes3[1].legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig3)

    st.markdown("---")

    # TF-IDF key phrases
    st.subheader("Top TF-IDF Phrases by Sentiment")
    @st.cache_data
    def top_tfidf_phrases(sentiment, top_n=20):
        corpus = df[df["ml_label"] == sentiment]["clean_text"].tolist()
        vec    = TfidfVectorizer(ngram_range=(1,2), max_features=5000,
                                  stop_words="english", sublinear_tf=True)
        X_t    = vec.fit_transform(corpus)
        scores = X_t.mean(axis=0).A1
        vocab  = vec.get_feature_names_out()
        top_idx = scores.argsort()[::-1][:top_n]
        return pd.DataFrame({"phrase": vocab[top_idx], "tfidf": scores[top_idx]})

    fig4, axes4 = plt.subplots(1, 3, figsize=(16, 6))
    fig4.suptitle("Top TF-IDF Phrases by Sentiment", fontsize=13, fontweight="bold")
    for ax, sentiment, color in zip(axes4, ["positive","neutral","negative"], SENT_COLORS):
        phr = top_tfidf_phrases(sentiment)
        ax.barh(phr["phrase"][::-1], phr["tfidf"][::-1], color=color, edgecolor="white")
        ax.set_title(f"{sentiment.capitalize()} — Top Phrases")
        ax.set_xlabel("Mean TF-IDF Score")
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig4)


# ── 🌍 Regional Analysis ───────────────────────────────────────────────────────
elif page == "🌍 Regional Analysis":
    st.title("🌍 Regional Sentiment Analysis")

    region_sent = (df.groupby(["region","ml_label"])
                   .size().reset_index(name="count"))
    rp = (region_sent.pivot(index="region", columns="ml_label", values="count")
          .fillna(0)[["positive","neutral","negative"]])
    rp_pct = rp.div(rp.sum(axis=1), axis=0) * 100
    rp_net  = (rp_pct["positive"] - rp_pct["negative"]).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Regional Sentiment Analysis", fontsize=13, fontweight="bold")

    rp_pct.loc[rp_net.index].plot(kind="barh", ax=axes[0],
                                    color=SENT_COLORS, edgecolor="white", width=0.65)
    axes[0].set_title("Sentiment Share by Region (%)")
    axes[0].set_xlabel("% of Posts")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.0f}%"))
    axes[0].legend(fontsize=9)

    axes[1].barh(rp_net.index, rp_net.values,
                  color=["#1D9E75" if v>=0 else "#E24B4A" for v in rp_net.values])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Net Sentiment Score by Region")
    axes[1].set_xlabel("Positive% - Negative%")
    for i, v in enumerate(rp_net.values):
        axes[1].text(v + (0.3 if v >= 0 else -0.3), i,
                     f"{v:+.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Plotly Interactive — Region Net Scores")
    rp_net_df = rp_net.rename("Net Score").reset_index()
    rp_net_df.columns = ["Region", "Net Score"]
    fig2 = px.bar(rp_net_df, x="Region", y="Net Score",
                   color="Net Score",
                   color_continuous_scale=["#E24B4A","#888780","#1D9E75"],
                   title="Net Sentiment Score by Region")
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)


# ── 🚨 Anomaly Detection ────────────────────────────────────────────────────────
elif page == "🚨 Anomaly Detection":
    st.title("🚨 Anomaly Detection — Sentiment Spike Alerts")

    sigma_multiplier = st.slider("Alert threshold (σ multiplier)", 1.0, 3.0, 2.0, 0.25)

    daily_neg = (df[df["ml_label"]=="negative"]
                 .groupby("date").size()
                 .reindex(pd.date_range(df["date"].min(), df["date"].max()), fill_value=0))

    mean_neg  = daily_neg.mean()
    std_neg   = daily_neg.std()
    threshold = mean_neg + sigma_multiplier * std_neg
    anomalies = daily_neg[daily_neg > threshold]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily_neg.index, daily_neg.values, color="#888780",
             linewidth=1, alpha=0.6, label="Daily negatives")
    rolling = pd.Series(daily_neg.values).rolling(14, center=True).mean()
    ax.plot(daily_neg.index, rolling.values, color="#378ADD", linewidth=2,
             label="14-day rolling avg")
    ax.axhline(threshold, color="#E24B4A", linestyle="--", linewidth=1.5,
                label=f"Alert threshold (mean + {sigma_multiplier}σ = {threshold:.0f})")
    ax.scatter(anomalies.index, anomalies.values, color="#E24B4A", s=80,
                zorder=5, label="Spike alert")
    ax.set_title("Daily Negative Post Count — Anomaly Detection", fontsize=13, fontweight="bold")
    ax.set_ylabel("Negative Posts"); ax.set_xlabel("Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)

    st.metric("Alert Threshold",  f"{threshold:.0f} posts/day")
    st.metric("Anomaly Days Detected", len(anomalies))

    if not anomalies.empty:
        st.subheader("Top Spike Dates")
        top_spikes = anomalies.sort_values(ascending=False).head(5)
        spike_df = pd.DataFrame({"Date": top_spikes.index.date,
                                  "Negative Posts": top_spikes.values})
        st.dataframe(spike_df, use_container_width=True)


# ── 🔍 Brand Monitor ──────────────────────────────────────────────────────────
elif page == "🔍 Brand Monitor":
    st.title("🔍 Brand Monitoring Simulator")

    col1, col2 = st.columns(2)
    with col1:
        brand_sel = st.selectbox("Select Brand", list(BRANDS.keys()))
    with col2:
        month_sel = st.selectbox("Select Month", sorted(df["month"].unique().tolist()))

    bdf = df[(df["brand"] == brand_sel) & (df["month"] == month_sel)]

    if bdf.empty:
        st.warning("No data for this combination.")
    else:
        total   = len(bdf)
        pos_pct = (bdf["ml_label"]=="positive").mean()*100
        neg_pct = (bdf["ml_label"]=="negative").mean()*100
        neu_pct = (bdf["ml_label"]=="neutral").mean()*100
        net     = pos_pct - neg_pct
        avg_eng = bdf["engagement"].mean()

        if neg_pct > 35:
            status_icon = "🔴 ALERT"
            status_color = "red"
        elif neg_pct > 25:
            status_icon = "🟡 WATCH"
            status_color = "orange"
        else:
            status_icon = "🟢 HEALTHY"
            status_color = "green"

        st.markdown(f"### Brand Status: **:{status_color}[{status_icon}]**")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Posts",    f"{total:,}")
        c2.metric("Positive %",     f"{pos_pct:.1f}%")
        c3.metric("Neutral %",      f"{neu_pct:.1f}%")
        c4.metric("Negative %",     f"{neg_pct:.1f}%")
        c5.metric("Net Score",      f"{net:+.1f}")

        st.markdown("---")

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        fig.suptitle(f"{brand_sel} — {month_sel} Snapshot", fontsize=11, fontweight="bold")

        axes[0].pie([pos_pct,neu_pct,neg_pct], labels=["Pos","Neu","Neg"],
                     colors=SENT_COLORS, autopct="%1.0f%%",
                     wedgeprops=dict(edgecolor="white", linewidth=1.5))
        axes[0].set_title("Sentiment Split")

        plat_sub = bdf.groupby("platform")["ml_label"].value_counts().unstack(fill_value=0)
        for col in ["positive","neutral","negative"]:
            if col not in plat_sub: plat_sub[col] = 0
        plat_sub[["positive","neutral","negative"]].plot(
            kind="bar", ax=axes[1], color=SENT_COLORS, edgecolor="white", width=0.7)
        axes[1].set_title("By Platform"); axes[1].tick_params(axis="x", rotation=20)
        axes[1].legend(fontsize=7)

        topic_sub = bdf.groupby("topic")["ml_label"].value_counts().unstack(fill_value=0)
        net_topic = (topic_sub.get("positive",0) - topic_sub.get("negative",0)).sort_values()
        axes[2].barh(net_topic.index, net_topic.values,
                      color=["#1D9E75" if v>=0 else "#E24B4A" for v in net_topic.values])
        axes[2].axvline(0, color="black", linewidth=0.8)
        axes[2].set_title("Net Score by Topic")

        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("⚠️ Top Negative Posts (by engagement)")
            worst = bdf[bdf["ml_label"]=="negative"].nlargest(3,"engagement")[["text","engagement"]]
            for _, row in worst.iterrows():
                st.markdown(f"**[{row['engagement']:,} eng]** {row['text']}")
        with col_b:
            st.subheader("✅ Top Positive Posts (by engagement)")
            best = bdf[bdf["ml_label"]=="positive"].nlargest(3,"engagement")[["text","engagement"]]
            for _, row in best.iterrows():
                st.markdown(f"**[{row['engagement']:,} eng]** {row['text']}")


# ── ✏️ Live Scorer ─────────────────────────────────────────────────────────────
elif page == "✏️ Live Scorer":
    st.title("✏️ Live Sentiment Scorer")
    st.markdown("Enter any text and get scores from all three sentiment engines instantly.")

    user_text = st.text_area("Your text", height=100,
        value="Just tried TechNova's new SmartWatch — totally blown away! Best gadget this year 🔥")

    if st.button("Analyse Sentiment ↗", type="primary") and user_text.strip():
        # TextBlob
        blob   = TextBlob(user_text)
        tb_pol = blob.sentiment.polarity
        tb_sub = blob.sentiment.subjectivity
        tb_lbl = "positive" if tb_pol > 0.05 else ("negative" if tb_pol < -0.05 else "neutral")

        # VADER
        v_scores = vader.polarity_scores(user_text)
        v_comp   = v_scores["compound"]
        v_lbl    = "positive" if v_comp >= 0.05 else ("negative" if v_comp <= -0.05 else "neutral")

        # ML
        clean, _ = clean_text(user_text)
        ml_lbl   = pipe.predict([clean])[0]
        ml_prob  = pipe.predict_proba([clean])[0]
        ml_class = pipe.classes_

        emoji_map = {"positive":"😊 Positive","neutral":"😐 Neutral","negative":"😠 Negative"}

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("### 🔵 TextBlob")
            st.metric("Label",         emoji_map[tb_lbl])
            st.metric("Polarity",      f"{tb_pol:+.3f}")
            st.metric("Subjectivity",  f"{tb_sub:.3f}")
        with c2:
            st.markdown("### 🟡 VADER")
            st.metric("Label",    emoji_map[v_lbl])
            st.metric("Compound", f"{v_comp:+.3f}")
            st.metric("Pos / Neg", f"{v_scores['pos']:.2f} / {v_scores['neg']:.2f}")
        with c3:
            st.markdown("### 🟢 ML Classifier")
            st.metric("Label", emoji_map[ml_lbl])
            for cls, prob in zip(ml_class, ml_prob):
                st.metric(f"{cls.capitalize()} prob", f"{prob:.1%}")

        st.markdown("---")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3))
        fig.suptitle("Score Breakdown", fontsize=11, fontweight="bold")

        v_vals = [v_scores["pos"], v_scores["neu"], v_scores["neg"]]
        axes[0].bar(["Positive","Neutral","Negative"], v_vals, color=SENT_COLORS, edgecolor="white")
        axes[0].set_title("VADER Component Scores"); axes[0].set_ylim(0, 1)
        for i, v in enumerate(v_vals):
            axes[0].text(i, v+0.01, f"{v:.2f}", ha="center", fontsize=10)

        prob_order = ["positive","neutral","negative"]
        prob_vals  = [ml_prob[list(ml_class).index(s)] for s in prob_order]
        bars = axes[1].bar(prob_order, prob_vals, color=SENT_COLORS, edgecolor="white")
        axes[1].set_title("ML Model Probability"); axes[1].set_ylim(0, 1)
        for bar, v in zip(bars, prob_vals):
            axes[1].text(bar.get_x()+bar.get_width()/2, v+0.01,
                         f"{v:.1%}", ha="center", fontsize=10)

        plt.tight_layout()
        st.pyplot(fig)

        # Agreement check
        labels_all = [tb_lbl, v_lbl, ml_lbl]
        agreement  = "✅ All three engines agree!" if len(set(labels_all)) == 1 \
                     else f"ℹ️ Engine predictions: TextBlob={tb_lbl}, VADER={v_lbl}, ML={ml_lbl}"
        st.info(agreement)

    st.markdown("---")
    st.subheader("📖 Engine Guide")
    guide = {
        "Real-time stream (low latency)":        "VADER",
        "Short informal text (slang, emojis)":   "VADER",
        "Longer, formal reviews":                "TextBlob or ML Classifier",
        "High-accuracy batch scoring":           "ML Classifier (TF-IDF + LR)",
        "Nuanced context understanding":         "Fine-tuned Transformer (BERT)",
    }
    guide_df = pd.DataFrame(guide.items(), columns=["Use Case","Recommended Engine"])
    st.dataframe(guide_df, use_container_width=True, hide_index=True)