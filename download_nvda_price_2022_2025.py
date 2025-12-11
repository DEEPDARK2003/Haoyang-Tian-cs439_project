# download_nvda_price_2022_2025.py
import yfinance as yf
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw"); RAW_DIR.mkdir(parents=True, exist_ok=True)
output_path = RAW_DIR / "nvda_price_2022_2025.csv"

print("Downloading NVDA 2022-01-01 ~ 2025-05-01 ...")
nvda = yf.download("NVDA", start="2022-01-01", end="2025-05-01", group_by="column")
nvda = nvda.reset_index()
nvda.to_csv(output_path, index=False)
print(f"Saved: {output_path}")
