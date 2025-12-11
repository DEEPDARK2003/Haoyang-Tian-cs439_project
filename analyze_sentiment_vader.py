import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from pathlib import Path
INPUT_PATH = Path("data/processed/reddit_posts_clean.csv")
OUTPUT_PATH = Path("data/processed/reddit_posts_with_sentiment.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(INPUT_PATH)
print("Initial Lines:", len(df))
print(df.head())
analyzer = SentimentIntensityAnalyzer()
def get_compound(text):
    if pd.isna(text):
        return 0.0
    return analyzer.polarity_scores(text)["compound"]
print("VADER...")
df["sentiment"] = df["clean_text"].apply(get_compound)
df.to_csv(OUTPUT_PATH, index=False)
print(f"saved to: {OUTPUT_PATH}")
print(df.head())
