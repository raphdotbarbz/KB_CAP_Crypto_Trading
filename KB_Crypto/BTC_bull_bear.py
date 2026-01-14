import pandas as pd
import numpy as np

# ---- config ----
CSV_IN = "BTC_history.csv"
CSV_OUT = "btc_bull_bear.csv"
TIME_COL = "time"   # your unix timestamp column (seconds)

# ---- load ----
df = pd.read_csv(CSV_IN)

# ---- parse unix time robustly (seconds or milliseconds) ----
t = pd.to_numeric(df[TIME_COL], errors="coerce")

# Heuristic: if values look like milliseconds since epoch, use ms; else seconds
# (ms timestamps are ~13 digits; seconds are ~10 digits)
unit = "ms" if t.dropna().median() > 1e12 else "s"

df["dt_utc"] = pd.to_datetime(t, unit=unit, errors="coerce", utc=True)
df["dt"] = df["dt_utc"].dt.tz_convert(None)  # timezone-naive UTC for comparisons

# End of ongoing period = last timestamp in your dataset (good for backtests)
end_ongoing = df["dt"].max()

# ---- define regimes (start-inclusive, end-exclusive) ----
periods = [
    ("BTC Bull Run 1",            "2009-10-05", "2011-06-08"),
    ("BTC Bear Market 1",         "2011-06-08", "2011-11-18"),
    ("BTC Bull Run 2",            "2011-11-18", "2013-11-29"),
    ("BTC Bear Market 2",         "2013-11-29", "2015-01-14"),
    ("BTC Bull Run 3",            "2015-01-14", "2017-12-17"),
    ("BTC Bear Market 3",         "2017-12-17", "2018-12-15"),
    ("BTC Bull Run 4",            "2018-12-15", "2021-11-10"),
    ("BTC Bear Market 4",         "2021-11-10", "2022-11-21"),
    ("MOST RECENT BULL (ONGOING)","2022-11-21", end_ongoing),
]

conds, choices = [], []
for label, start, end in periods:
    start = pd.to_datetime(start)
    end = pd.to_datetime(end) if not isinstance(end, pd.Timestamp) else end
    conds.append((df["dt"] >= start) & (df["dt"] < end))
    choices.append(label)

df["market_cycle"] = np.select(conds, choices, default="Unlabeled / Outside range")

# Optional: simpler bull/bear flag
df["regime"] = np.where(df["market_cycle"].str.contains("Bear"), "Bear",
                 np.where(df["market_cycle"].str.contains("Bull"), "Bull", "Other"))

# ---- save ----
df.to_csv(CSV_OUT, index=False)

print(f"Detected unix unit: {unit}")
print("Saved:", CSV_OUT)
print(df["market_cycle"].value_counts(dropna=False))
