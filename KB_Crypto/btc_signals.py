"""
btc_signals.py
--------------
Signal exploration + simple BTC backtest on a single BTC CSV with schema:
time,open,high,low,close,Volume  (time is Unix seconds)

Examples:
  # Signals + backtest from 2024 onward, plot + save outputs
  python btc_signals.py --file BTC_1D.csv --mode peak_to_trough \
    --min_drop 0.10 --win_min 1 --win_max 5 --cooldown 2 --start 2024-01-01 \
    --hold 7 --entry_delay 1 --fee_bps 5 --slip_bps 0 \
    --rebound_days 3 5 10 --plot --save_signals --save_series
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------
# Loading
# -----------------------
def load_btc_csv(path: Path) -> pd.DataFrame:
    """Load BTC_1D.csv and return DataFrame indexed by UTC-naive datetime with a 'close' column."""
    df = pd.read_csv(path)
    cols = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols)

    need = {"time", "close"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV must contain {need}, got {df.columns.tolist()}")

    dt = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    df["datetime"] = dt
    df = df.set_index("datetime").sort_index()

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    return df[["close"]]


# -----------------------
# Signal construction
# -----------------------
def make_signals_close_only(
    close: pd.Series,
    min_drop: float,
    win_min: int,
    win_max: int,
    mode: str = "peak_to_trough",
    cooldown_days: int = 2,
) -> pd.DataFrame:
    """
    Build signals on close-only series.
    Returns a DataFrame with: close, signal(bool), drop_best(float), window_best(int)

    mode:
      - 'end_to_end'    : ret_N = close/close.shift(N) - 1
      - 'peak_to_trough': dd_N  = close/rolling_max(close.shift(1), N) - 1
    """
    s = close.sort_index().astype(float)
    idx = s.index

    Ns = list(range(int(win_min), int(win_max) + 1))
    drops_per_N = {}

    if mode == "end_to_end":
        for N in Ns:
            drops_per_N[N] = s.pct_change(N)
    elif mode == "peak_to_trough":
        s_shift = s.shift(1)
        for N in Ns:
            roll_max = s_shift.rolling(window=N, min_periods=N).max()
            drops_per_N[N] = s / roll_max - 1.0
    else:
        raise ValueError("mode must be 'end_to_end' or 'peak_to_trough'")

    drops = pd.DataFrame(drops_per_N, index=idx)

    drop_best = drops.min(axis=1)
    window_best = drops.idxmin(axis=1).astype("Int64")

    signal_raw = drop_best <= -float(min_drop)

    # Cooldown
    if cooldown_days and cooldown_days > 1:
        cooled = []
        last_sig = None
        for dt, flag in signal_raw.fillna(False).items():
            if flag and (last_sig is None or (dt - last_sig).days >= cooldown_days):
                cooled.append(True)
                last_sig = dt
            else:
                cooled.append(False)
        signal = pd.Series(cooled, index=idx)
    else:
        signal = signal_raw.fillna(False)

    out = pd.DataFrame(
        {"close": s, "signal": signal.astype(bool), "drop_best": drop_best, "window_best": window_best},
        index=idx,
    )
    return out


# -----------------------
# Rebound quality
# -----------------------
def add_rebound_metrics(df_sig: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """
    Add forward returns from the SIGNAL DAY close:
      fwd_{k}d = close[t+k] / close[t] - 1
    """
    out = df_sig.copy()
    for k in horizons:
        out[f"fwd_{k}d"] = out["close"].shift(-k) / out["close"] - 1.0
    return out


# -----------------------
# Simple BTC backtest (enter/exit)
# -----------------------
def next_index(idx: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp | None:
    loc = idx.searchsorted(dt, side="left")
    if loc >= len(idx):
        return None
    return idx[loc]


def backtest_btc_from_signals(
    close: pd.Series,
    signals: pd.Series,
    hold_days: int = 7,
    entry_delay_days: int = 1,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    - Enters on the next available close after a signal (delay = entry_delay_days).
    - Holds for hold_days and exits on that close.
    - Skips signals while in a trade (no overlapping).
    - Builds DAILY equity curve using daily BTC returns when in position.
    - Applies fees/slippage (bps) as one-off impacts on entry/exit days.
    """
    s = close.sort_index().astype(float)
    idx = s.index

    # Daily BTC returns
    daily_r = s.pct_change().fillna(0.0)

    fee = (fee_bps + slippage_bps) / 1e4  # one-way cost
    in_trade = False
    trades = []
    position = pd.Series(0, index=idx, dtype=float)

    # Build trades list
    for sig_dt in signals.index[signals]:
        if in_trade:
            continue
        desired_entry = sig_dt + pd.Timedelta(days=entry_delay_days)
        entry_dt = next_index(idx, desired_entry)
        if entry_dt is None:
            break
        desired_exit = entry_dt + pd.Timedelta(days=hold_days)
        exit_dt = next_index(idx, desired_exit)
        if exit_dt is None:
            break

        ent = float(s.loc[entry_dt])
        ex = float(s.loc[exit_dt])
        gross = (ex / ent) - 1.0
        net = (1 + gross) * (1 - 2 * fee) - 1.0  # fees at entry+exit

        trades.append(
            {
                "signal_dt": sig_dt,
                "entry_dt": entry_dt,
                "exit_dt": exit_dt,
                "entry_px": ent,
                "exit_px": ex,
                "gross": gross,
                "net": net,
                "hold_days": (exit_dt - entry_dt).days,
            }
        )

        # Mark position ON from the day AFTER entry close through exit day
        # (since we buy at the close, gain applies from next day)
        pos_start = next_index(idx, entry_dt + pd.Timedelta(days=1))
        if pos_start is None:
            break
        pos_slice = position.index[(position.index >= pos_start) & (position.index <= exit_dt)]
        position.loc[pos_slice] = 1.0

        # Skip signals until after exit
        in_trade = True
        # advance in_trade flag off once we pass exit
        # (implicit via skipping because we iterate signal dates only)

        # Allow new trades after exit
        # We do this by setting in_trade=False if next signal date >= exit_dt
        # Easy approach: set a guard timestamp
        guard_exit = exit_dt

        # Update in_trade for subsequent signals:
        # (When the loop sees the next signal >= guard_exit, the above 'in_trade' will still be True,
        # so set it to False here:)
        for future_dt in signals.index[signals.index.searchsorted(sig_dt, "left"):]:
            if future_dt >= guard_exit:
                in_trade = False
                break

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        equity = pd.DataFrame({"equity": [1.0]}, index=[idx[0]])
        summary = {"n_trades": 0, "total_return": 0.0, "CAGR": 0.0, "max_drawdown": 0.0, "sharpe": np.nan}
        return trades_df, equity, summary

    # Strategy daily returns = BTC daily returns * position (lagged correctly)
    strat_r = position.shift(0) * daily_r  # position is already applied starting the day after entry close

    # Apply fees as negative shocks on entry/exit days
    for _, row in trades_df.iterrows():
        e_day = row["entry_dt"]
        x_day = row["exit_dt"]
        if e_day in strat_r.index:
            strat_r.loc[e_day] += -fee
        if x_day in strat_r.index:
            strat_r.loc[x_day] += -fee

    # Daily equity curve (start at 1.0)
    equity = (1.0 + strat_r).cumprod().to_frame("equity")

    # Basic stats
    total_return = float(equity["equity"].iloc[-1] - 1.0)
    # Annualize based on calendar days in the backtest window
    days = (equity.index[-1] - equity.index[0]).days
    years = max(days / 365.25, 1e-9)
    CAGR = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan

    # Max drawdown on daily equity
    cum = equity["equity"].values
    peaks = np.maximum.accumulate(cum)
    dd = cum / peaks - 1.0
    max_dd = float(dd.min())

    # Daily Sharpe (no rf)
    mu = float(strat_r.mean())
    sigma = float(strat_r.std(ddof=1))
    sharpe = (mu / sigma) * np.sqrt(365) if sigma > 0 else np.nan

    summary = {
        "n_trades": int(len(trades_df)),
        "total_return": total_return,
        "CAGR": float(CAGR),
        "max_drawdown": max_dd,
        "sharpe": float(sharpe) if not np.isnan(sharpe) else np.nan,
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
    }
    return trades_df, equity, summary


# -----------------------
# Plot helpers
# -----------------------
def plot_btc_with_signals(df_sig: pd.DataFrame, out_png: Path) -> None:
    s = df_sig["close"]
    sig_idx = df_sig.index[df_sig["signal"]]
    plt.figure(figsize=(12, 5))
    s.plot()
    if len(sig_idx) > 0:
        plt.scatter(sig_idx, s.loc[sig_idx], s=60, marker="o", label="Signals")
        plt.legend()
    plt.title("BTC Close with Signals")
    plt.xlabel("Date")
    plt.ylabel("BTC Close")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def plot_equity(equity: pd.DataFrame, out_png: Path) -> None:
    plt.figure(figsize=(12, 5))
    equity["equity"].plot()
    plt.title("Strategy Equity (BTC-only)")
    plt.xlabel("Date")
    plt.ylabel("Equity (start = 1.0)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# -----------------------
# CLI
# -----------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BTC drop signals + simple BTC backtest on BTC_1D.csv")
    p.add_argument("--file", type=str, required=True, help="Path to BTC_1D.csv (time,open,high,low,close,Volume).")
    # Signal params
    p.add_argument("--mode", type=str, default="peak_to_trough", choices=["peak_to_trough", "end_to_end"])
    p.add_argument("--min_drop", type=float, default=0.10, help="Minimum drop threshold (e.g., 0.10 = 10%).")
    p.add_argument("--win_min", type=int, default=1, help="Minimum window size (days).")
    p.add_argument("--win_max", type=int, default=5, help="Maximum window size (days).")
    p.add_argument("--cooldown", type=int, default=2, help="Cooldown days between signals.")
    p.add_argument("--start", type=str, default="2024-01-01", help="Only test signals from this date onward (YYYY-MM-DD).")
    p.add_argument("--rebound_days", type=int, nargs="*", default=[3, 5, 10], help="Forward-return horizons to add.")
    # Backtest params
    p.add_argument("--hold", type=int, default=7, help="Holding period (days).")
    p.add_argument("--entry_delay", type=int, default=1, help="Days after signal to enter (0=same close).")
    p.add_argument("--fee_bps", type=float, default=5.0, help="One-way fee (bps).")
    p.add_argument("--slip_bps", type=float, default=0.0, help="One-way slippage (bps).")
    # Outputs
    p.add_argument("--plot", action="store_true", help="Save plots.")
    p.add_argument("--save_signals", action="store_true", help="Save CSV of signal dates + stats.")
    p.add_argument("--save_series", action="store_true", help="Save CSV of full series (daily).")
    p.add_argument("--outdir", type=str, default="out_btc_signals", help="Output directory.")
    return p


def main():
    args = build_parser().parse_args()

    file_path = Path(args.file)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading {file_path} …")
    df = load_btc_csv(file_path)

    # Restrict start date
    if args.start:
        start_ts = pd.Timestamp(args.start)
        df = df.loc[start_ts:]
        if df.empty:
            raise ValueError(f"No data at or after {args.start}. Check your --start or CSV range.")

    close = df["close"]

    # Build signals
    df_sig = make_signals_close_only(
        close=close,
        min_drop=args.min_drop,
        win_min=args.win_min,
        win_max=args.win_max,
        mode=args.mode,
        cooldown_days=args.cooldown,
    )

    # Rebounds (from signal-day close)
    df_sig = add_rebound_metrics(df_sig, args.rebound_days)

    # Summary of signals
    sig_mask = df_sig["signal"]
    sig_count = int(sig_mask.sum())
    first_sig = str(df_sig.index[sig_mask][0].date()) if sig_count else "N/A"
    last_sig = str(df_sig.index[sig_mask][-1].date()) if sig_count else "N/A"

    print("\n🧪 Signal summary")
    print(f"Mode: {args.mode}")
    print(f"Range: {df_sig.index.min().date()} → {df_sig.index.max().date()}")
    print(f"min_drop: {args.min_drop:.2%} | window: {args.win_min}-{args.win_max} days | cooldown: {args.cooldown}")
    print(f"Count: {sig_count} | First: {first_sig} | Last: {last_sig}")

    tag = f"{args.mode}_drop{int(args.min_drop*100)}_w{args.win_min}-{args.win_max}_cd{args.cooldown}_from{pd.Timestamp(args.start).date()}"

    # Save signals CSV (signal dates only, with stats + rebounds)
    if args.save_signals and sig_count:
        out_csv = out_dir / f"BTC_signals_{tag}.csv"
        cols = ["close", "drop_best", "window_best"] + [c for c in df_sig.columns if c.startswith("fwd_")]
        df_sig.loc[sig_mask, cols].reset_index(names="datetime").to_csv(out_csv, index=False)
        print(f"💾 Saved signal dates → {out_csv}")

    # Save full daily series
    if args.save_series:
        out_series = out_dir / f"BTC_signal_series_{tag}.csv"
        df_sig.reset_index(names="datetime").to_csv(out_series, index=False)
        print(f"💾 Saved full series → {out_series}")

    # Backtest on BTC using these signals
    trades_df, equity_df, summary = backtest_btc_from_signals(
        close=close,
        signals=df_sig["signal"],
        hold_days=args.hold,
        entry_delay_days=args.entry_delay,
        fee_bps=args.fee_bps,
        slippage_bps=args.slip_bps,
    )

    trades_path = out_dir / f"BTC_trades_{tag}.csv"
    equity_path = out_dir / f"BTC_equity_{tag}.csv"
    trades_df.to_csv(trades_path, index=False)
    equity_df.to_csv(equity_path)
    print(f"\n📊 Backtest summary: {summary}")
    print(f"💾 Saved trades → {trades_path}")
    print(f"💾 Saved equity → {equity_path}")

    # Plots
    if args.plot:
        sig_png = out_dir / f"BTC_signals_{tag}.png"
        eq_png = out_dir / f"BTC_equity_{tag}.png"
        plot_btc_with_signals(df_sig, sig_png)
        plot_equity(equity_df, eq_png)
        print(f"🖼️ Saved signal plot → {sig_png}")
        print(f"🖼️ Saved equity plot → {eq_png}")


if __name__ == "__main__":
    main()
