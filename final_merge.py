import pandas as pd
from pathlib import Path

# Paths
base_dir = Path("data/processed")

tweets_path = base_dir / "nvidia_tweets_with_sentiment.csv"
reddit_path = base_dir / "reddit_posts_with_sentiment.csv"
price_path  = base_dir / "nvda_price_with_labels.csv"

output_path = base_dir / "final_dataset.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

print("Tweets file:", tweets_path)
print("Reddit file:", reddit_path)
print("Price file:", price_path)

# Load datasets
tweets_df = pd.read_csv(tweets_path)
reddit_df = pd.read_csv(reddit_path)
price_df  = pd.read_csv(price_path)

print("\nTweets columns:", tweets_df.columns.tolist())
print("Reddit columns:", reddit_df.columns.tolist())
print("Price columns:", price_df.columns.tolist())

# Convert date columns
tweets_df["date"] = pd.to_datetime(tweets_df["date"]).dt.date
reddit_df["date"] = pd.to_datetime(reddit_df["date"]).dt.date

price_df["Date"] = pd.to_datetime(price_df["Date"])
price_df["date"] = price_df["Date"].dt.date

# Aggregate Twitter sentiment features by day
tweets_daily = (
    tweets_df
    .groupby("date")
    .agg(
        tw_avg_sent=("sentiment", "mean"),
        tw_vol=("sentiment", "std"),
        tw_posts=("sentiment", "count")
    )
    .reset_index()
)

tweets_daily["tw_vol"] = tweets_daily["tw_vol"].fillna(0)

print("\nTwitter daily aggregated sample:")
print(tweets_daily.head())

# Aggregate Reddit sentiment features by day
reddit_daily = (
    reddit_df
    .groupby("date")
    .agg(
        rd_avg_sent=("sentiment", "mean"),
        rd_vol=("sentiment", "std"),
        rd_posts=("sentiment", "count")
    )
    .reset_index()
)

reddit_daily["rd_vol"] = reddit_daily["rd_vol"].fillna(0)

print("\nReddit daily aggregated sample:")
print(reddit_daily.head())

# Select necessary price columns
price_cols_to_keep = ["date", "Open", "High", "Low", "Close", "Volume", "Price_Up"]
price_df = price_df[price_cols_to_keep].copy()

# Merge price with Twitter and Reddit features
merged = pd.merge(price_df, tweets_daily, on="date", how="left")
merged = pd.merge(merged, reddit_daily, on="date", how="left")

# Fill missing sentiment/count values with zero
for col in ["tw_avg_sent", "tw_vol", "tw_posts",
            "rd_avg_sent", "rd_vol", "rd_posts"]:
    if col in merged.columns:
        merged[col] = merged[col].fillna(0)

# Sort by date
merged = merged.sort_values("date")

print("\nMerged dataset sample:")
print(merged.head())

# Save final dataset
merged.to_csv(output_path, index=False)

print("\nFinal dataset generated.")
print("Saved to:", output_path)
print("Final columns:", merged.columns.tolist())
print("Number of samples:", len(merged))
