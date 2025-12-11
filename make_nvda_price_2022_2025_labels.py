"""
make_nvda_price_2022_2025_labels.py

Generates next-day movement labels from NVDA price data (2022–2025).
"""

import pandas as pd
from pathlib import Path

RAW_PRICE_PATH = Path("data/raw/nvda_price_2022_2025.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = PROCESSED_DIR / "nvda_price_2022_2025_with_labels.csv"

RETURN_THRESHOLD = 0.01  # threshold for defining large moves


def main():
    print(f"Reading raw price data from: {RAW_PRICE_PATH}")
    df = pd.read_csv(RAW_PRICE_PATH)

    print("Original columns:", df.columns.tolist())
    print("Original rows:", len(df))

    # Remove rows where Date is missing
    before_drop = len(df)
    df = df.dropna(subset=["Date"]).copy()
    print(f"Rows removed due to missing Date: {before_drop - len(df)}")

    # Parse and sort Date column
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Ensure numeric types
    num_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before_num_drop = len(df)
    df = df.dropna(subset=["Close"]).copy()
    print(f"Rows removed due to invalid Close: {before_num_drop - len(df)}")

    # Next-day close
    df["Close_Next_Day"] = df["Close"].shift(-1)
    df = df.dropna(subset=["Close_Next_Day"]).copy()

    # Next-day return
    df["next_day_return"] = (df["Close_Next_Day"] - df["Close"]) / df["Close"]

    # Binary up/down label
    df["Price_Up"] = (df["next_day_return"] > 0).astype(int)

    # Large-move label
    df["big_move_label"] = pd.NA
    df.loc[df["next_day_return"] > RETURN_THRESHOLD, "big_move_label"] = 1
    df.loc[df["next_day_return"] < -RETURN_THRESHOLD, "big_move_label"] = 0

    num_big_up = (df["big_move_label"] == 1).sum()
    num_big_down = (df["big_move_label"] == 0).sum()

    print(f"Big up days (1): {num_big_up}")
    print(f"Big down days (0): {num_big_down}")
    print("Final rows:", len(df))

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved labeled price data to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

