import pandas as pd
from pathlib import Path

# -----------------------------
# 1. Configuration
# -----------------------------

# Path to the input CSV (adjust if your path is different)
INPUT_PATH = Path("data/processed/nvda_price_with_labels.csv")

# Output paths
OUTPUT_WITH_RETURN = Path("data/processed/nvda_price_with_return.csv")
OUTPUT_BIG_MOVES   = Path("data/processed/nvda_price_big_moves_labels.csv")

# Create output directory if it does not exist
OUTPUT_WITH_RETURN.parent.mkdir(parents=True, exist_ok=True)

# Threshold for defining a "big move" (e.g., 1% = 0.01)
RETURN_THRESHOLD = 0.01


# -----------------------------
# 2. Load price data
# -----------------------------

print(f"Reading price data from: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

print("Original columns:", df.columns.tolist())
print("Number of rows:", len(df))


# -----------------------------
# 3. Compute next-day return
# -----------------------------

# Ensure required columns exist
required_cols = ["Close", "Close_Next_Day"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Compute next-day return: (Close_{t+1} - Close_t) / Close_t
df["next_day_return"] = (df["Close_Next_Day"] - df["Close"]) / df["Close"]

# Save a version with the continuous returns (no filtering yet)
df.to_csv(OUTPUT_WITH_RETURN, index=False)
print(f"Saved price data with next_day_return to: {OUTPUT_WITH_RETURN}")


# -----------------------------
# 4. Create big-move labels
# -----------------------------

# Initialize label column with NaN
df["big_move_label"] = pd.NA

# Label 1 for significant up days (return > +threshold)
df.loc[df["next_day_return"] > RETURN_THRESHOLD, "big_move_label"] = 1

# Label 0 for significant down days (return < -threshold)
df.loc[df["next_day_return"] < -RETURN_THRESHOLD, "big_move_label"] = 0

# Count how many rows are labeled
num_up = (df["big_move_label"] == 1).sum()
num_down = (df["big_move_label"] == 0).sum()
print(f"Number of big up days (label=1): {num_up}")
print(f"Number of big down days (label=0): {num_down}")

# -----------------------------
# 5. Filter out small-move days
# -----------------------------

before_filter = len(df)

# Keep only rows with non-null labels (i.e., big moves)
df_big_moves = df.dropna(subset=["big_move_label"]).copy()

after_filter = len(df_big_moves)
print(f"Filtered out small-move days: {before_filter - after_filter} rows")
print(f"Remaining big-move rows: {after_filter}")

# Convert label column to integer type (0/1)
df_big_moves["big_move_label"] = df_big_moves["big_move_label"].astype(int)

# -----------------------------
# 6. Save final labeled dataset
# -----------------------------

df_big_moves.to_csv(OUTPUT_BIG_MOVES, index=False)

print("✅ Label engineering completed!")
print(f"Big-move labeled data saved to: {OUTPUT_BIG_MOVES}")
print("Final columns:", df_big_moves.columns.tolist())
