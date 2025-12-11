# ==============================
# make_labels.py
# Generate next-day movement labels from NVDA price history
# ==============================

import pandas as pd
from pathlib import Path

# Paths
INPUT_PATH = Path("data/raw/nvda_price_2018_2022.csv")
OUTPUT_PATH = Path("data/processed/nvda_price_with_labels.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load raw price file
price_df = pd.read_csv(INPUT_PATH)

print("Original columns:", price_df.columns.tolist())
print("Head of raw data:")
print(price_df.head())

# Convert first column to Date (the file's first column contains date strings)
date_col_name = price_df.columns[0]
price_df["Date"] = pd.to_datetime(price_df[date_col_name], errors="coerce")

# Drop rows where date conversion failed
before = len(price_df)
price_df = price_df.dropna(subset=["Date"])
print(f"Rows removed due to invalid dates: {before - len(price_df)}")

# Sort by date
price_df = price_df.sort_values("Date")

# Convert price-related columns to numeric types
for col in ["Close", "High", "Low", "Open", "Volume"]:
    if col in price_df.columns:
        price_df[col] = pd.to_numeric(price_df[col], errors="coerce")

# Drop rows missing Close
before = len(price_df)
price_df = price_df.dropna(subset=["Close"])
print(f"Rows removed due to missing Close: {before - len(price_df)}")

# Create next-day close
price_df["Close_Next_Day"] = price_df["Close"].shift(-1)

# Binary label: 1 if tomorrow's close > today's close
price_df["Price_Up"] = (price_df["Close_Next_Day"] > price_df["Close"]).astype(int)

# Drop last row (no next-day close)
before = len(price_df)
price_df = price_df.dropna(subset=["Close_Next_Day"])
print(f"Removed last row without next-day price: {before - len(price_df)}")

# Columns to export
cols_to_keep = [
    "Date", "Open", "High", "Low", "Close", "Volume",
    "Close_Next_Day", "Price_Up"
]
cols_to_keep = [c for c in cols_to_keep if c in price_df.columns]

# Save processed file
price_df[cols_to_keep].to_csv(OUTPUT_PATH, index=False)

print("Label generation completed.")
print("Saved to:", OUTPUT_PATH)
print(price_df[cols_to_keep].head())
