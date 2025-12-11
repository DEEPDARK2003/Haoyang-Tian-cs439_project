import pandas as pd
from pathlib import Path

def check_dates(name, path, date_col):
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    print(f"\n=== {name} ===")
    print("Rows:", len(df))
    print("Min date:", df[date_col].min())
    print("Max date:", df[date_col].max())

check_dates("nvda_price_with_labels", "data/processed/nvda_price_with_labels.csv", "Date")
check_dates("twitter_daily_features", "data/processed/twitter_daily_features.csv", "date")
check_dates("reddit_daily_features", "data/processed/reddit_daily_features.csv", "date")
check_dates("social_price_big_moves_dataset", "data/processed/social_price_big_moves_dataset.csv", "date")
