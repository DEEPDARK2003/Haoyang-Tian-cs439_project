"""
news_sentiment_daily_features.py

Computes sentiment scores for NVDA news using VADER and FinBERT,
then aggregates daily sentiment features for downstream modeling.
"""

import pandas as pd
from pathlib import Path
import re
from datetime import datetime

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# Paths
INPUT_PATH = Path("data/raw/NVDA_news_2022_2025_sub.csv")
OUTPUT_NEWS_SENT = Path("data/processed/nvda_news_with_sentiment.csv")
OUTPUT_DAILY_FEAT = Path("data/processed/nvda_news_daily_features.csv")

OUTPUT_NEWS_SENT.parent.mkdir(parents=True, exist_ok=True)

TEXT_COL = "Summary"
TIME_COL = "time_published"

FINBERT_MODEL_NAME = "ProsusAI/finbert"


def parse_time_published(time_str: str):
    if pd.isna(time_str):
        return None

    time_str = re.sub(r"[^0-9T]", "", str(time_str))

    try:
        return datetime.strptime(time_str, "%Y%m%dT%H%M%S")
    except ValueError:
        try:
            return datetime.strptime(time_str, "%Y%m%dT%H%M")
        except ValueError:
            return None


def compute_vader_compound(analyzer, text: str) -> float:
    if pd.isna(text):
        return 0.0
    scores = analyzer.polarity_scores(str(text))
    return scores.get("compound", 0.0)


def compute_finbert_scores(tokenizer, model, text: str, device: str = "cpu"):
    if pd.isna(text) or str(text).strip() == "":
        return 0.0, "neutral"

    encoded = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length"
    )

    for k in encoded:
        encoded[k] = encoded[k].to(device)

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

    neg_prob, neu_prob, pos_prob = float(probs[0]), float(probs[1]), float(probs[2])
    finbert_sent = pos_prob - neg_prob

    if pos_prob == max(pos_prob, neu_prob, neg_prob):
        label = "positive"
    elif neg_prob == max(pos_prob, neu_prob, neg_prob):
        label = "negative"
    else:
        label = "neutral"

    return finbert_sent, label


# Load news data
print(f"Reading news data from: {INPUT_PATH}")
news_df = pd.read_csv(INPUT_PATH)

print("Original columns:", news_df.columns.tolist())
print("Number of rows:", len(news_df))

news_df[TEXT_COL] = news_df[TEXT_COL].astype(str).fillna("")
news_df = news_df[news_df[TEXT_COL].str.strip() != ""].copy()
print("Rows after removing empty text:", len(news_df))

# Parse datetime
if TIME_COL not in news_df.columns:
    raise ValueError(f"Column '{TIME_COL}' not found in input CSV.")

print("Parsing time_published...")
news_df["datetime"] = news_df[TIME_COL].apply(parse_time_published)
news_df = news_df.dropna(subset=["datetime"]).copy()
news_df["date"] = news_df["datetime"].dt.date
print("Rows after removing invalid datetime:", len(news_df))

# Initialize sentiment models
print("Initializing VADER...")
vader_analyzer = SentimentIntensityAnalyzer()

print(f"Loading FinBERT model: {FINBERT_MODEL_NAME}")
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
finbert_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
finbert_model.to(device)
finbert_model.eval()

print(f"Using device: {device}")

# Compute sentiment
vader_scores = []
finbert_scores = []
finbert_labels = []

print("Computing sentiment for each item...")

for idx, row in news_df.iterrows():
    text = row[TEXT_COL]

    v_score = compute_vader_compound(vader_analyzer, text)
    f_score, f_label = compute_finbert_scores(tokenizer, finbert_model, text, device=device)

    vader_scores.append(v_score)
    finbert_scores.append(f_score)
    finbert_labels.append(f_label)

    if (idx + 1) % 500 == 0:
        print(f"Processed {idx + 1} rows...")

news_df["vader_compound"] = vader_scores
news_df["finbert_sent"] = finbert_scores
news_df["finbert_label"] = finbert_labels

news_df.to_csv(OUTPUT_NEWS_SENT, index=False)
print(f"Saved per-news sentiment to: {OUTPUT_NEWS_SENT}")

# Aggregate daily features
print("Aggregating daily features...")

news_df["is_pos"] = (news_df["finbert_label"] == "positive").astype(int)
news_df["is_neg"] = (news_df["finbert_label"] == "negative").astype(int)
news_df["is_neu"] = (news_df["finbert_label"] == "neutral").astype(int)

daily = (
    news_df
    .groupby("date")
    .agg(
        news_count=("finbert_sent", "count"),
        news_finbert_avg=("finbert_sent", "mean"),
        news_finbert_std=("finbert_sent", "std"),
        news_finbert_max=("finbert_sent", "max"),
        news_finbert_min=("finbert_sent", "min"),
        news_vader_avg=("vader_compound", "mean"),
        news_vader_std=("vader_compound", "std"),
        news_vader_max=("vader_compound", "max"),
        news_vader_min=("vader_compound", "min"),
        num_pos_news=("is_pos", "sum"),
        num_neg_news=("is_neg", "sum"),
        num_neu_news=("is_neu", "sum"),
    )
    .reset_index()
)

for col in ["news_finbert_std", "news_vader_std"]:
    daily[col] = daily[col].fillna(0.0)

daily["pos_ratio"] = daily["num_pos_news"] / daily["news_count"]
daily["neg_ratio"] = daily["num_neg_news"] / daily["news_count"]

daily["pos_ratio"] = daily["pos_ratio"].fillna(0.0)
daily["neg_ratio"] = daily["neg_ratio"].fillna(0.0)

daily = daily.sort_values("date")

daily.to_csv(OUTPUT_DAILY_FEAT, index=False)
print(f"Saved daily features to: {OUTPUT_DAILY_FEAT}")
print("Columns:", daily.columns.tolist())
print("Number of rows:", len(daily))
