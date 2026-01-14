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
    --start_capital 10000 --position_frac 0.10 --stop_loss 0.15 \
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
    """Add forward returns from the SIGNAL DAY close: fwd_{k}d = close[t+k] / close[t] - 1."""
    out = df_sig.copy()
    for k in horizons:
        out[f"fwd_{k}d"] = out["close"].shift(-k) / out["close"] - 1.0
    return out


# -----------------------
# Helpers
# -----------------------
def next_index(idx: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp | None:
    loc = idx.searchsorted(dt, side="left")
    if loc >= len(idx):
        return None
    return idx[loc]


# -----------------------
# Backtest with capital, position sizing, stop loss
# -----------------------
def backtest_btc_from_signals(
    close: pd.Series,
    signals: pd.Series,
    hold_days: int = 7,
    entry_delay_days: int = 1,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    start_capital: float = 10_000.0,
    position_frac: float = 0.10,
    stop_loss: float = 0.15,
    leverage: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Daily simulation with compounding equity & leverage:
      - Exposure each day = position_frac * leverage of current equity.
      - One-way fee impact = fee_bps * position_frac * leverage (as fraction of equity) on entry and exit.
      - Returns while in position: equity *= (1 + position_frac * leverage * daily_return).
      - Stop checks the *leveraged* move from entry: leverage * (close/entry - 1) <= -stop_loss.
    """
    s = close.sort_index().astype(float)
    idx = s.index
    daily_r = s.pct_change().fillna(0.0)

    fee_frac = (fee_bps + slippage_bps) / 1e4                   # fee per $ notional
    fee_one_way_on_equity = fee_frac * position_frac * leverage # as fraction of equity

    equity = pd.Series(start_capital, index=idx, dtype=float)

    # Build desired entry dates (signal + delay)
    sig_dates = list(signals.index[signals])
    desired_entries = []
    for sig_dt in sig_dates:
        de = next_index(idx, sig_dt + pd.Timedelta(days=entry_delay_days))
        if de is not None:
            desired_entries.append(de)
    desired_entries = sorted(pd.unique(pd.Index(desired_entries)))

    in_pos = False
    entry_dt = None
    exit_target = None
    entry_px = np.nan
    eq_entry = None
    entry_idx_ptr = 0

    trades = []

    for i, dt in enumerate(idx):
        if i > 0:
            equity.iloc[i] = equity.iloc[i - 1]

        # Enter at today's close if scheduled and flat
        if (not in_pos) and entry_idx_ptr < len(desired_entries) and desired_entries[entry_idx_ptr] == dt:
            in_pos = True
            entry_dt = dt
            entry_px = float(s.loc[dt])
            exit_target = next_index(idx, dt + pd.Timedelta(days=hold_days))

            # Entry fee on notional = equity * position_frac * leverage
            equity.iloc[i] *= (1.0 - fee_one_way_on_equity)
            eq_entry = equity.iloc[i]
            entry_idx_ptr += 1

        # Apply daily return only after entry day
        if in_pos and dt > entry_dt:
            equity.iloc[i] *= (1.0 + position_frac * leverage * daily_r.loc[dt])

        # Check stop or timed exit at today's close
        if in_pos:
            coin_gross = (s.loc[dt] / entry_px) - 1.0           # underlying move from entry
            lev_move = leverage * coin_gross                    # leveraged move
            time_up = (exit_target is not None and dt >= exit_target)
            stop_hit = (lev_move <= -float(stop_loss))

            if stop_hit or time_up:
                # Exit fee on notional
                equity.iloc[i] *= (1.0 - fee_one_way_on_equity)

                exit_dt = dt
                exit_px = float(s.loc[dt])

                # Per-trade net on leveraged position (ignores position_frac by design; R is per-unit risk)
                position_net = lev_move
                position_net_after_fees = (1.0 + position_net) * (1.0 - 2 * fee_one_way_on_equity) - 1.0

                R = position_net_after_fees / float(stop_loss) if stop_loss > 0 else np.nan
                pnl_usd = equity.loc[dt] - (eq_entry if eq_entry is not None else equity.loc[dt])

                trades.append({
                    "entry_dt": entry_dt, "exit_dt": exit_dt,
                    "entry_px": entry_px, "exit_px": exit_px,
                    "coin_gross": coin_gross,
                    "position_net_before_fees": position_net,
                    "position_net_after_fees": position_net_after_fees,
                    "R_multiple": R,
                    "hold_days": (exit_dt - entry_dt).days,
                    "pnl_usd": float(pnl_usd),
                    "leverage": float(leverage),
                    "position_frac": float(position_frac),
                })

                in_pos = False
                entry_dt = None
                exit_target = None
                entry_px = np.nan
                eq_entry = None

        while entry_idx_ptr < len(desired_entries) and desired_entries[entry_idx_ptr] < dt:
            entry_idx_ptr += 1

    trades_df = pd.DataFrame(trades)
    equity_df = equity.to_frame("equity")

    # Daily metrics
    total_return = float(equity_df["equity"].iloc[-1] / equity_df["equity"].iloc[0] - 1.0)
    days = max((equity_df.index[-1] - equity_df.index[0]).days, 1)
    years = days / 365.25
    CAGR = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan

    cum = equity_df["equity"].values
    peaks = np.maximum.accumulate(cum)
    dd = cum / peaks - 1.0
    max_dd = float(dd.min())

    strat_r = equity_df["equity"].pct_change().fillna(0.0)
    mu = float(strat_r.mean())
    sigma = float(strat_r.std(ddof=1))
    sharpe = (mu / sigma) * np.sqrt(365) if sigma > 0 else np.nan
    downside = float(np.std(np.minimum(strat_r.values, 0.0), ddof=1))
    sortino = (mu / downside) * np.sqrt(365) if downside > 0 else np.nan

    # Trade stats (based on leveraged per-trade results after fees)
    n_trades = int(len(trades_df))
    wins = trades_df["position_net_after_fees"] > 0 if n_trades else pd.Series(dtype=bool)
    hit_rate = float(wins.mean()) if n_trades else np.nan
    gross_win = float(trades_df.loc[wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    gross_loss = float(-trades_df.loc[~wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else np.nan)

    avg_R = float(trades_df["R_multiple"].mean()) if n_trades else np.nan
    avg_win_R = float(trades_df.loc[wins, "R_multiple"].mean()) if n_trades and wins.any() else np.nan
    avg_loss_R = float(trades_df.loc[~wins, "R_multiple"].mean()) if n_trades and (~wins).any() else np.nan
    expectancy_R = avg_R

    summary = {
        "start_capital": float(equity_df["equity"].iloc[0]),
        "end_capital": float(equity_df["equity"].iloc[-1]),
        "total_return": total_return,
        "CAGR": float(CAGR),
        "max_drawdown": max_dd,
        "sharpe": float(sharpe) if not np.isnan(sharpe) else np.nan,
        "sortino": float(sortino) if not np.isnan(sortino) else np.nan,
        "n_trades": n_trades,
        "hit_rate": hit_rate,
        "profit_factor": float(profit_factor) if profit_factor is not np.inf else np.inf,
        "avg_R_multiple": avg_R,
        "avg_win_R": avg_win_R,
        "avg_loss_R": avg_loss_R,
        "expectancy_R": expectancy_R,
        "position_frac": float(position_frac),
        "leverage": float(leverage),
        "stop_loss": float(stop_loss),
    }
    return trades_df, equity_df, summary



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
    plt.ylabel("Equity ($)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# -----------------------
# CLI
# -----------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BTC drop signals + BTC backtest with capital, sizing, and stop loss.")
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
    # NEW: capital/sizing/stop
    p.add_argument("--start_capital", type=float, default=10_000.0, help="Starting capital in USD.")
    p.add_argument("--position_frac", type=float, default=0.10, help="Fraction of equity deployed when in position (e.g., 0.10 = 10%).")
    p.add_argument("--stop_loss", type=float, default=0.15, help="Stop loss as fraction from entry (e.g., 0.15 = 15%).")
    p.add_argument("--leverage", type=float, default=1.0, help="Leverage multiple (e.g., 1.0 = no leverage, 3.0 = 3x).")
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
    print(f"Signals: {sig_count} | First: {first_sig} | Last: {last_sig}")

    tag = f"{args.mode}_drop{int(args.min_drop*100)}_w{args.win_min}-{args.win_max}_cd{args.cooldown}_from{pd.Timestamp(args.start).date()}_cap{int(args.start_capital)}_pf{int(args.position_frac*100)}_sl{int(args.stop_loss*100)}"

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

    # Backtest on BTC using these signals WITH capital/sizing/stop
    trades_df, equity_df, summary = backtest_btc_from_signals(
        close=close,
        signals=df_sig["signal"],
        hold_days=args.hold,
        entry_delay_days=args.entry_delay,
        fee_bps=args.fee_bps,
        slippage_bps=args.slip_bps,
        start_capital=args.start_capital,
        position_frac=args.position_frac,
        stop_loss=args.stop_loss,
        leverage=args.leverage,
    )

    trades_path = out_dir / f"BTC_trades_{tag}.csv"
    equity_path = out_dir / f"BTC_equity_{tag}.csv"
    trades_df.to_csv(trades_path, index=False)
    equity_df.to_csv(equity_path)
    print(f"\n📊 Backtest summary:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:>16}: {v:.6g}")
        else:
            print(f"  {k:>16}: {v}")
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
