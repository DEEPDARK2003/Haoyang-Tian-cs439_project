"""
reddit_sentiment_daily_features.py

Computes sentiment scores for NVDA-related Reddit posts using VADER and FinBERT,
then aggregates daily sentiment features for downstream modeling.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

INPUT_PATH = Path("data/processed/reddit_posts_with_sentiment.csv")

OUTPUT_POST_SENT = Path("data/processed/reddit_posts_with_new_sentiment.csv")
OUTPUT_DAILY_FEAT = Path("data/processed/reddit_daily_features.csv")

OUTPUT_POST_SENT.parent.mkdir(parents=True, exist_ok=True)

TEXT_COL_CLEAN = "clean_text"
TEXT_COL_RAW = "raw_text"
DATE_COL = "date"

FINBERT_MODEL_NAME = "ProsusAI/finbert"


def parse_date(date_str: str):
    """Parse date string into a date object if possible."""
    if pd.isna(date_str):
        return None
    s = str(date_str).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    try:
        return pd.to_datetime(s).date()
    except Exception:
        return None


def get_text(row):
    """Use clean_text if available, otherwise fall back to raw_text."""
    clean = str(row.get(TEXT_COL_CLEAN, "")).strip()
    raw = str(row.get(TEXT_COL_RAW, "")).strip()
    return clean if clean else raw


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


print(f"Reading Reddit posts from: {INPUT_PATH}")
df = pd.read_csv(INPUT_PATH)

print("Original columns:", df.columns.tolist())
print("Original rows:", len(df))

if DATE_COL not in df.columns:
    raise ValueError(f"Column '{DATE_COL}' not found in Reddit CSV.")

df["date"] = df[DATE_COL].apply(parse_date)
df = df.dropna(subset=["date"]).copy()
print("Rows after dropping invalid dates:", len(df))

print("Initializing VADER...")
vader_analyzer = SentimentIntensityAnalyzer()

print(f"Loading FinBERT model: {FINBERT_MODEL_NAME}")
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
finbert_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
finbert_model.to(device)
finbert_model.eval()

print(f"Using device: {device}")

vader_scores = []
finbert_scores = []
finbert_labels = []
texts_used = []

print("Computing sentiment for each Reddit post...")

for idx, row in df.iterrows():
    text = get_text(row)
    texts_used.append(text)

    v_score = compute_vader_compound(vader_analyzer, text)
    f_score, f_label = compute_finbert_scores(tokenizer, finbert_model, text, device=device)

    vader_scores.append(v_score)
    finbert_scores.append(f_score)
    finbert_labels.append(f_label)

    if (idx + 1) % 5000 == 0:
        print(f"Processed {idx + 1} posts...")

df["rd_text_used"] = texts_used
df["rd_vader_compound"] = vader_scores
df["rd_finbert_sent"] = finbert_scores
df["rd_finbert_label"] = finbert_labels

df.to_csv(OUTPUT_POST_SENT, index=False)
print(f"Saved post-level sentiment to: {OUTPUT_POST_SENT}")

print("Aggregating daily Reddit features...")

df["rd_is_pos"] = (df["rd_finbert_label"] == "positive").astype(int)
df["rd_is_neg"] = (df["rd_finbert_label"] == "negative").astype(int)
df["rd_is_neu"] = (df["rd_finbert_label"] == "neutral").astype(int)

daily = (
    df.groupby("date")
    .agg(
        rd_count=("rd_finbert_sent", "count"),
        rd_finbert_avg=("rd_finbert_sent", "mean"),
        rd_finbert_std=("rd_finbert_sent", "std"),
        rd_finbert_max=("rd_finbert_sent", "max"),
        rd_finbert_min=("rd_finbert_sent", "min"),
        rd_vader_avg=("rd_vader_compound", "mean"),
        rd_vader_std=("rd_vader_compound", "std"),
        rd_vader_max=("rd_vader_compound", "max"),
        rd_vader_min=("rd_vader_compound", "min"),
        rd_num_pos=("rd_is_pos", "sum"),
        rd_num_neg=("rd_is_neg", "sum"),
        rd_num_neu=("rd_is_neu", "sum"),
    )
    .reset_index()
)

for col in ["rd_finbert_std", "rd_vader_std"]:
    daily[col] = daily[col].fillna(0.0)

daily["rd_pos_ratio"] = daily["rd_num_pos"] / daily["rd_count"]
daily["rd_neg_ratio"] = daily["rd_num_neg"] / daily["rd_count"]
daily["rd_pos_ratio"] = daily["rd_pos_ratio"].fillna(0.0)
daily["rd_neg_ratio"] = daily["rd_neg_ratio"].fillna(0.0)

daily = daily.sort_values("date")
daily.to_csv(OUTPUT_DAILY_FEAT, index=False)

print(f"Saved daily Reddit features to: {OUTPUT_DAILY_FEAT}")
print("Daily Reddit feature columns:", daily.columns.tolist())
print("Number of daily rows:", len(daily))
