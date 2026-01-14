from __future__ import annotations
import os, re, glob
import pandas as pd

# ---- CONFIG ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIRS = ["BLUE_CHIP", "MAJORS"]
SINGLE_FILES = ["BTC_1D.csv"]
OUTPUT_PATH = os.path.join(BASE_DIR, "ALL_COINS_CLOSES.csv")

# ---- HELPERS ----
def _read_one_csv(path: str) -> pd.DataFrame:
    """Reads one OHLCV CSV and keeps only datetime, symbol, close."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Convert Unix timestamp to datetime
    df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)

    # Infer symbol from filename
    symbol = re.sub(r"_?1d\\.csv$", "", os.path.basename(path), flags=re.IGNORECASE).upper()

    # Keep only close data
    df = df[["datetime", "close"]].copy()
    df["symbol"] = symbol

    # Ensure numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    # Drop missing values and sort
    df = df.dropna(subset=["close"]).sort_values("datetime")
    return df

def _gather_paths() -> list[str]:
    paths = []
    for sub in DATA_DIRS:
        full = os.path.join(BASE_DIR, sub)
        if os.path.isdir(full):
            paths.extend(glob.glob(os.path.join(full, "*.csv")))
    for f in SINGLE_FILES:
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p):
            paths.append(p)
    return sorted(paths)

# ---- MAIN ----
if __name__ == "__main__":
    all_paths = _gather_paths()
    if not all_paths:
        raise FileNotFoundError("No CSVs found in data directories.")

    dfs = [_read_one_csv(p) for p in all_paths]
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol", "datetime"]).sort_values(["symbol", "datetime"])

    # Optionally pivot wide for quick analysis
    df_wide = df.pivot(index="datetime", columns="symbol", values="close")

    # Save both
    df.to_csv(OUTPUT_PATH, index=False)
    df_wide.to_csv(OUTPUT_PATH.replace(".csv", "_WIDE.csv"))

    print(f"✅ Saved tidy data to: {OUTPUT_PATH}")
    print(f"✅ Saved wide data to: {OUTPUT_PATH.replace('.csv', '_WIDE.csv')}")
    print("Symbols:", df['symbol'].unique())
    print("Date range:", df['datetime'].min(), "→", df['datetime'].max())
