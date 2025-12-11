import pandas as pd
import re
from pathlib import Path

INPUT_PATH = Path("data/raw/Reddit Stock Related Posts.csv")
OUTPUT_PATH = Path("data/processed/reddit_posts_clean.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

ONLY_NVDA = True  # Filter only NVDA-related posts (set False to disable)

print("Reading raw Reddit posts...")
df = pd.read_csv(INPUT_PATH, encoding="utf-8")
print("Original row count:", len(df))
print("Original columns:", df.columns.tolist())

# Remove unnamed columns
for col in df.columns:
    if col.lower().startswith("unnamed"):
        print(f"Removing extra column: {col}")
        df = df.drop(columns=[col])

# Expected columns in dataset
expected_cols = [
    "id", "created_utc", "subreddit", "author",
    "title", "selftext", "permalink", "url"
]

missing = [c for c in expected_cols if c not in df.columns]
if missing:
    print("Warning: Some expected columns are missing:", missing)

# Keep only known columns
cols_to_keep = [c for c in expected_cols if c in df.columns]
df = df[cols_to_keep].copy()

print("Converting created_utc to datetime...")
df["created_dt"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce", utc=True)

before = len(df)
df = df.dropna(subset=["created_dt"])
print(f"Rows removed due to invalid created_dt: {before - len(df)}")

# Extract date
df["date"] = df["created_dt"].dt.date

# Fill missing text fields
df["title"] = df["title"].fillna("")
df["selftext"] = df["selftext"].fillna("")
df["raw_text"] = df["title"] + " " + df["selftext"]

# Remove empty posts
before = len(df)
df["raw_text_stripped"] = df["raw_text"].str.strip()
df = df[df["raw_text_stripped"] != ""]
print(f"Removed empty posts: {before - len(df)}")

# Remove duplicates by id
if "id" in df.columns:
    before = len(df)
    df = df.drop_duplicates(subset=["id"])
    print(f"Removed duplicated posts by id: {before - len(df)}")
else:
    print("Column 'id' not found — skipping duplicate removal.")

# Regex patterns
url_pattern = re.compile(r"http\S+")
subreddit_pattern = re.compile(r"/r/\w+")

def clean_text(text: str) -> str:
    text = text.lower()
    text = text.replace("$nvda", " CASHTAG_NVDA ")
    text = text.replace("$nvidia", " CASHTAG_NVIDIA ")
    text = url_pattern.sub(" ", text)
    text = subreddit_pattern.sub(" ", text)
    text = text.replace("#", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("cashtag_nvda", "nvda")
    text = text.replace("cashtag_nvidia", "nvidia")
    return text

print("Cleaning Reddit texts...")
df["clean_text"] = df["raw_text"].apply(clean_text)

# Filter for NVDA mentions
if ONLY_NVDA:
    print("Filtering posts mentioning NVDA / NVIDIA...")
    mask_nvda = (
        df["clean_text"].str.contains(r"\bnvda\b", na=False) |
        df["clean_text"].str.contains(r"\bnvidia\b", na=False)
    )
    before = len(df)
    df = df[mask_nvda]
    print(f"Remaining rows after NVDA filtering: {len(df)} (removed {before - len(df)})")
else:
    print("Keeping all posts (no NVDA filtering).")

# Drop temporary column
df = df.drop(columns=["raw_text_stripped"])

print(f"Saving cleaned Reddit posts to: {OUTPUT_PATH}")
df.to_csv(OUTPUT_PATH, index=False)

print("Cleaning complete!")
print("Final columns:", df.columns.tolist())
print("Final row count:", len(df))
