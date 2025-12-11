import pandas as pd
import re
from pathlib import Path
INPUT_PATH = Path("data/raw/Nvidia Tweets.csv")
OUTPUT_PATH = Path("data/processed/nvidia_tweets_clean.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
print("Reading raw tweets...")
df = pd.read_csv(INPUT_PATH, encoding="utf-8")
print("Initial Rows:", len(df))
print("Initial Colume Names:", df.columns.tolist())
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
    print("Delete 'Unnamed: 0'")
expected_cols = ["Datetime", "Tweet Id", "Text", "Username"]
missing = [c for c in expected_cols if c not in df.columns]
if missing:
    print(missing)
cols_to_keep = [c for c in expected_cols if c in df.columns]
df = df[cols_to_keep].copy()
print("Converting Datetime column...")
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
df["Text"] = df["Text"].astype(str)
before = len(df)
df = df.dropna(subset=["Datetime"])
before = len(df)
df["Text_stripped"] = df["Text"].str.strip()
df = df[df["Text_stripped"] != ""]
if "Tweet Id" in df.columns:
    before = len(df)
    df = df.drop_duplicates(subset=["Tweet Id"])
else:
    print("No'Tweet Id'Colume")
url_pattern = re.compile(r"http\S+")
mention_pattern = re.compile(r"@\w+")
def clean_text(text: str) -> str:
    text = text.lower()
    text = url_pattern.sub(" ", text)
    text = mention_pattern.sub(" ", text)
    text = text.replace("#", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
print("Cleaning tweet texts...")
df["clean_text"] = df["Text"].apply(clean_text)
df["date"] = df["Datetime"].dt.date
df = df.drop(columns=["Text_stripped"])

print(f"Saving cleaned tweets to: {OUTPUT_PATH}")
df.to_csv(OUTPUT_PATH, index=False)

print("Cleaning Done")
print("Final Colume Names:", df.columns.tolist())
print("Final Rows:", len(df))
