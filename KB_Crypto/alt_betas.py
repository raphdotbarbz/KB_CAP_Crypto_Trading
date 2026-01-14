"""
market_stats.py
---------------
Compute descriptive + relationship metrics across crypto assets:
- Mean, StdDev (daily returns)
- Beta vs BTC
- Correlation matrix
- Cointegration p-values vs BTC

Input:
    ALL_COINS_CLOSES_WIDE_TRIMMED.csv
Output:
    market_stats_summary.csv
    market_corr_matrix.csv
    market_coint_matrix.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

# ---------- CONFIG ----------
DATA_FILE = Path(__file__).parent / "ALL_COINS_CLOSES_WIDE_TRIMMED.csv"
OUT_SUMMARY = Path(__file__).parent / "market_stats_summary.csv"
OUT_CORR = Path(__file__).parent / "market_corr_matrix.csv"
OUT_COINT = Path(__file__).parent / "market_coint_matrix.csv"

# ---------- LOAD ----------
print(f"📂 Loading {DATA_FILE}")
df = pd.read_csv(DATA_FILE, parse_dates=["datetime"])
df = df.set_index("datetime").sort_index()

# Drop any all-NaN columns
df = df.dropna(axis=1, how="all")

# Clean column names
df.columns = [c.replace("_1D.CSV", "") for c in df.columns]

# ---------- RETURNS ----------
rets = df.pct_change().dropna()

# ---------- BASIC STATS ----------
mean_daily = rets.mean()
std_daily = rets.std()
annualized_vol = std_daily * np.sqrt(365)

summary = pd.DataFrame({
    "mean_daily": mean_daily,
    "std_daily": std_daily,
    "ann_vol": annualized_vol,
})

# ---------- BETA vs BTC ----------
btc_col = "BTC"
if btc_col not in rets.columns:
    raise ValueError(f"BTC column '{btc_col}' not found. Columns = {rets.columns.tolist()}")

r_btc = rets[btc_col]
var_btc = np.var(r_btc, ddof=1)

betas = {}
for col in rets.columns:
    cov = np.cov(rets[col], r_btc, ddof=1)[0, 1]
    betas[col] = cov / var_btc

summary["beta_vs_BTC"] = pd.Series(betas)

# ---------- CORRELATION MATRIX ----------
corr_matrix = rets.corr()

# ---------- COINTEGRATION TESTS ----------
coins = rets.columns
coint_pvals = pd.DataFrame(index=coins, columns=coins, dtype=float)

for c1 in coins:
    for c2 in coins:
        if c1 == c2:
            coint_pvals.loc[c1, c2] = np.nan
        else:
            try:
                score, pvalue, _ = coint(df[c1], df[c2])
                coint_pvals.loc[c1, c2] = pvalue
            except Exception:
                coint_pvals.loc[c1, c2] = np.nan

# ---------- SAVE ----------
summary.to_csv(OUT_SUMMARY)
corr_matrix.to_csv(OUT_CORR)
coint_pvals.to_csv(OUT_COINT)

# ---------- DISPLAY ----------
print("\n📊 Summary (first few):")
print(summary.head())
print("\n🔗 Correlation matrix (BTC subset):")
print(corr_matrix["BTC"].sort_values(ascending=False))
print("\n🧩 Cointegration p-values (BTC subset):")
print(coint_pvals["BTC"].sort_values())

print(f"\n💾 Saved summary → {OUT_SUMMARY}")
print(f"💾 Saved correlation matrix → {OUT_CORR}")
print(f"💾 Saved cointegration matrix → {OUT_COINT}")
