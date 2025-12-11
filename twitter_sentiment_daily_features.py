"""
twitter_sentiment_daily_features.py

"""

import pandas as pd
from pathlib import Path
from datetime import datetime

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F


# Configuration
INPUT_PATH = Path("data/processed/nvidia_tweets_with_sentiment.csv")

OUTPUT_TWEET_SENT = Path("data/processed/nvidia_tweets_with_new_sentiment.csv")
OUTPUT_DAILY_FEAT = Path("data/processed/twitter_daily_features.csv")

OUTPUT_TWEET_SENT.parent.mkdir(parents=True, exist_ok=True)

TEXT_COL = "clean_text"
DATE_COL = "date"

FINBERT_MODEL_NAME = "ProsusAI/finbert"

# Helper functions
def parse_date(date_str: str):
    if pd.isna(date_str):
        return None
    s = str(date_str).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    try:
        return pd.to_datetime(s).date()
    except Exception:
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
        max_length=64,
        padding="max_length"
    )

    for k in encoded:
        encoded[k] = encoded[k].to(device)

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

    neg_prob = float(probs[0])
    neu_prob = float(probs[1])
    pos_prob = float(probs[2])

    finbert_sent = pos_prob - neg_prob

    if pos_prob == max(pos_prob, neu_prob, neg_prob):
        label = "positive"
    elif neg_prob == max(pos_prob, neu_prob, neg_prob):
        label = "negative"
    else:
        label = "neutral"

    return finbert_sent, label


# Load tweet data
print(f"Reading tweets from: {INPUT_PATH}")
df = pd.read_csv(INPUT_PATH)

print("Original columns:", df.columns.tolist())
print("Original rows:", len(df))

if TEXT_COL not in df.columns:
    raise ValueError(f"Column '{TEXT_COL}' not found in tweet CSV.")

# Ensure text column is string
df[TEXT_COL] = df[TEXT_COL].astype(str).fillna("")
df = df[df[TEXT_COL].str.strip() != ""].copy()
print("Rows after dropping empty texts:", len(df))

# Parse date column
if DATE_COL not in df.columns:
    raise ValueError(f"Column '{DATE_COL}' not found in tweet CSV.")

df["date"] = df[DATE_COL].apply(parse_date)
df = df.dropna(subset=["date"]).copy()

print("Rows after dropping invalid dates:", len(df))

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

# Compute sentiment per tweet
vader_scores = []
finbert_scores = []
finbert_labels = []

print("Computing sentiment for each tweet...")

for idx, row in df.iterrows():
    text = row[TEXT_COL]

    v_score = compute_vader_compound(vader_analyzer, text)
    f_score, f_label = compute_finbert_scores(tokenizer, finbert_model, text, device=device)

    vader_scores.append(v_score)
    finbert_scores.append(f_score)
    finbert_labels.append(f_label)

    if (idx + 1) % 5000 == 0:
        print(f"Processed {idx + 1} tweets...")

df["tw_vader_compound"] = vader_scores
df["tw_finbert_sent"] = finbert_scores
df["tw_finbert_label"] = finbert_labels

df.to_csv(OUTPUT_TWEET_SENT, index=False)
print(f"Saved tweet-level sentiment to: {OUTPUT_TWEET_SENT}")


# Aggregate daily features
print("Aggregating daily tweet features...")

df["tw_is_pos"] = (df["tw_finbert_label"] == "positive").astype(int)
df["tw_is_neg"] = (df["tw_finbert_label"] == "negative").astype(int)
df["tw_is_neu"] = (df["tw_finbert_label"] == "neutral").astype(int)

daily = (
    df.groupby("date")
    .agg(
        tw_count=("tw_finbert_sent", "count"),
        tw_finbert_avg=("tw_finbert_sent", "mean"),
        tw_finbert_std=("tw_finbert_sent", "std"),
        tw_finbert_max=("tw_finbert_sent", "max"),
        tw_finbert_min=("tw_finbert_sent", "min"),
        tw_vader_avg=("tw_vader_compound", "mean"),
        tw_vader_std=("tw_vader_compound", "std"),
        tw_vader_max=("tw_vader_compound", "max"),
        tw_vader_min=("tw_vader_compound", "min"),
        tw_num_pos=("tw_is_pos", "sum"),
        tw_num_neg=("tw_is_neg", "sum"),
        tw_num_neu=("tw_is_neu", "sum"),
    )
    .reset_index()
)

# Fill NaN std values
for col in ["tw_finbert_std", "tw_vader_std"]:
    daily[col] = daily[col].fillna(0.0)

daily["tw_pos_ratio"] = daily["tw_num_pos"] / daily["tw_count"]
daily["tw_neg_ratio"] = daily["tw_num_neg"] / daily["tw_count"]
daily["tw_pos_ratio"] = daily["tw_pos_ratio"].fillna(0.0)
daily["tw_neg_ratio"] = daily["tw_neg_ratio"].fillna(0.0)

daily = daily.sort_values("date")
daily.to_csv(OUTPUT_DAILY_FEAT, index=False)

print(f"Saved daily twitter features to: {OUTPUT_DAILY_FEAT}")
print("Daily twitter feature columns:", daily.columns.tolist())
print("Number of daily rows:", len(daily))
