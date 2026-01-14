"""
consolidation.py
----------------
Finds the common overlapping date range across all coins
in the ALL_COINS_CLOSES_WIDE.csv dataset and trims it so
that all coins have valid data over the same period.
Also cleans up column names (removes file suffixes like '_1D', '.CSV', etc.).
"""

import pandas as pd
from pathlib import Path
import re

# ---------- CONFIG ----------
DATA_FILE = Path(__file__).parent / "ALL_COINS_CLOSES_WIDE.csv"
OUTPUT_TRIMMED = Path(__file__).parent / "ALL_COINS_CLOSES_WIDE_TRIMMED.csv"
SUMMARY_FILE = Path(__file__).parent / "DATA_COVERAGE_SUMMARY.csv"

# ---------- LOAD ----------
print(f"📂 Loading dataset: {DATA_FILE}")
df = pd.read_csv(DATA_FILE, parse_dates=["datetime"])
df = df.set_index("datetime").sort_index()

print(f"✅ Loaded {df.shape[1]} raw columns, {len(df):,} rows total")

# ---------- CLEAN COLUMN NAMES ----------
def clean_symbol(name: str) -> str:
    """
    Clean coin symbol names by removing any trailing '_1D', '1D', '.CSV', '_1D.CSV', etc.
    Works regardless of case.
    Examples:
      BTC_1D.CSV -> BTC
      eth_1d -> ETH
      ARB_1D.csv -> ARB
    """
    # Remove any trailing pattern of optional underscore + 1D + optional .CSV
    cleaned = re.sub(r'(?i)(?:_?1d)?(?:\\.csv)?$', '', name)
    cleaned = cleaned.strip().upper()
    return cleaned

df.columns = [clean_symbol(c) for c in df.columns]

print("🧹 Cleaned column names:")
print(df.columns.tolist())

# ---------- FIND DATA COVERAGE ----------
coverage = []
for col in df.columns:
    series = df[col].dropna()
    start, end = series.index.min(), series.index.max()
    n_obs = len(series)
    coverage.append({"symbol": col, "start": start, "end": end, "n_obs": n_obs})

coverage_df = pd.DataFrame(coverage).sort_values("start").reset_index(drop=True)
coverage_df.to_csv(SUMMARY_FILE, index=False)
print(f"📑 Saved coverage summary → {SUMMARY_FILE}")

# ---------- FIND COMMON DATE RANGE ----------
common_start = coverage_df["start"].max()  # latest start
common_end = coverage_df["end"].min()      # earliest end

print("\n🕒 Common overlapping range:")
print(f"Start: {common_start.date()}   End: {common_end.date()}")

# ---------- TRIM TO COMMON RANGE ----------
trimmed = df.loc[common_start:common_end].dropna(how="any")

print(f"\n✅ Trimmed dataset shape: {trimmed.shape}")
print(f"Rows (days): {len(trimmed)} | Columns (coins): {trimmed.shape[1]}")

# ---------- SAVE ----------
trimmed.to_csv(OUTPUT_TRIMMED)
print(f"💾 Saved trimmed dataset → {OUTPUT_TRIMMED}")

# ---------- OPTIONAL: DISPLAY SUMMARY ----------
print("\nCoverage summary (first few rows):")
print(coverage_df.head(10))
