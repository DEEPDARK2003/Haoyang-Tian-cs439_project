import yfinance as yf
import pandas as pd
nvda = yf.download("NVDA", start="2018-01-01", end="2023-01-01")
print(nvda.head())
output_path = "data/raw/nvda_price_2018_2022.csv"
nvda.to_csv(output_path)

print(f"Save to: {output_path}")
