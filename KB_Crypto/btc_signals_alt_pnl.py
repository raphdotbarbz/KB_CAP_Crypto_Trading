"""
btc_signals_alt_pnl.py
----------------------
Use BTC drop signals to backtest ALL coins in
ALL_COINS_CLOSES_WIDE_TRIMMED.csv and produce per-coin PnL stats.

Includes:
- starting capital
- position size as a fraction of equity
- leverage

Input:
    ALL_COINS_CLOSES_WIDE_TRIMMED.csv

Example:
    python btc_signals_alt_pnl.py \
        --wide ALL_COINS_CLOSES_WIDE_TRIMMED.csv \
        --mode peak_to_trough --min_drop 0.03 --win_min 1 --win_max 5 \
        --cooldown 5 --start 2024-01-01 \
        --hold 7 --entry_delay 1 --fee_bps 5 --slip_bps 0 \
        --start_capital 10000 --position_frac 0.2 --leverage 3 \
        --outdir out_alt_from_btc
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


# -----------------------
# Signal construction (same as in btc_signals.py)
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
        {"close": s,
         "signal": signal.astype(bool),
         "drop_best": drop_best,
         "window_best": window_best},
        index=idx,
    )
    return out


# -----------------------
# Backtest on a single asset using given signals
# -----------------------
def next_index(idx: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp | None:
    loc = idx.searchsorted(dt, side="left")
    if loc >= len(idx):
        return None
    return idx[loc]


def backtest_asset_from_signals(
    close: pd.Series,
    signals: pd.Series,
    hold_days: int = 7,
    entry_delay_days: int = 1,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    start_capital: float = 10_000.0,
    position_frac: float = 0.2,
    leverage: float = 1.0,
):
    """
    Trade this asset using BTC-derived signals with capital & leverage:

      - Start with `start_capital`
      - For each trade, allocate position_frac * current_equity, levered by `leverage`
      - Equity change per trade:
            equity_after = equity_before * (1 + position_frac * leverage * net)
        where `net` is the asset's net % return after fees.
      - No overlapping trades.

    Returns:
      trades_df, equity_series (equity at trade exits), metrics_dict
    """
    s = close.dropna().sort_index()
    idx = s.index

    sig = signals.reindex(idx).fillna(False)
    # round-trip fee/slip fraction
    rt_fee = (fee_bps + slippage_bps) / 1e4 * 2.0

    trades = []
    last_exit = None
    equity = float(start_capital)

    for sig_dt in sig.index[sig]:
        # Skip if previous trade still open
        if last_exit is not None and sig_dt <= last_exit:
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
        gross = ex / ent - 1.0              # raw price return
        net = (1.0 + gross) * (1.0 - rt_fee) - 1.0   # after round-trip fees

        equity_before = equity
        equity_ret = position_frac * leverage * net
        equity_after = equity_before * (1.0 + equity_ret)
        equity = equity_after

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
                "equity_before": equity_before,
                "equity_after": equity_after,
                "equity_ret": equity_ret,
            }
        )
        last_exit = exit_dt

    trades_df = pd.DataFrame(trades)

    if trades_df.empty:
        equity_series = pd.Series([start_capital], index=[idx[0]], name="equity")
        metrics = {
            "start_capital": start_capital,
            "end_capital": start_capital,
            "total_return": 0.0,
            "CAGR": 0.0,
            "max_drawdown": 0.0,
            "sharpe": np.nan,
            "sortino": np.nan,
            "n_trades": 0,
            "hit_rate": np.nan,
            "profit_factor": np.nan,
            "avg_trade": np.nan,
            "median_trade": np.nan,
            "best_trade": np.nan,
            "worst_trade": np.nan,
            "expectancy": np.nan,
            "position_frac": position_frac,
            "leverage": leverage,
        }
        return trades_df, equity_series, metrics

    # Equity series (at exits)
    equity_series = pd.Series(
        trades_df["equity_after"].values,
        index=trades_df["exit_dt"],
        name="equity",
    )

    # ----- Metrics on equity -----
    eq_rets = trades_df["equity_ret"].values
    n_trades = len(eq_rets)

    start_time = trades_df["entry_dt"].iloc[0]
    end_time = trades_df["exit_dt"].iloc[-1]

    start_cap = float(trades_df["equity_before"].iloc[0])
    end_cap = float(trades_df["equity_after"].iloc[-1])
    total_return = end_cap / start_cap - 1.0

    years = max((end_time - start_time).days / 365.25, 1e-9)
    CAGR = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else np.nan

    # Max drawdown on equity (trade-level)
    cum = equity_series.values
    peaks = np.maximum.accumulate(cum)
    dd = cum / peaks - 1.0
    max_dd = float(dd.min())

    # Hit rate & profit factor using equity returns
    wins = eq_rets > 0
    losses = eq_rets <= 0
    hit_rate = float(wins.mean())
    gross_win = float(eq_rets[wins].sum()) if wins.any() else 0.0
    gross_loss = float(-eq_rets[losses].sum()) if losses.any() else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    avg_trade = float(np.nanmean(eq_rets))
    median_trade = float(np.nanmedian(eq_rets))
    best_trade = float(np.nanmax(eq_rets))
    worst_trade = float(np.nanmin(eq_rets))
    expectancy = avg_trade

    # Sharpe / Sortino via per-trade -> daily conversion
    hold_days = trades_df["hold_days"].to_numpy()
    if n_trades > 1:
        daily_equiv = (1.0 + eq_rets) ** (1.0 / np.maximum(hold_days, 1)) - 1.0
        mu = float(np.nanmean(daily_equiv))
        sigma = float(np.nanstd(daily_equiv, ddof=1))
        sharpe = (mu / sigma) * np.sqrt(365) if sigma > 0 else np.nan
        downside = float(np.nanstd(np.minimum(daily_equiv, 0), ddof=1))
        sortino = (mu / downside) * np.sqrt(365) if downside > 0 else np.nan
    else:
        sharpe = np.nan
        sortino = np.nan

    metrics = {
        "start_capital": start_cap,
        "end_capital": end_cap,
        "total_return": total_return,
        "CAGR": float(CAGR),
        "max_drawdown": max_dd,
        "sharpe": float(sharpe) if not np.isnan(sharpe) else np.nan,
        "sortino": float(sortino) if not np.isnan(sortino) else np.nan,
        "n_trades": int(n_trades),
        "hit_rate": hit_rate,
        "profit_factor": float(profit_factor) if profit_factor != np.inf else np.inf,
        "avg_trade": avg_trade,
        "median_trade": median_trade,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "expectancy": expectancy,
        "position_frac": position_frac,
        "leverage": leverage,
    }
    return trades_df, equity_series, metrics


# -----------------------
# CLI
# -----------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Per-coin PnL stats using BTC signals on ALL_COINS_CLOSES_WIDE_TRIMMED.csv"
    )
    p.add_argument("--wide", type=str, required=True,
                   help="Path to ALL_COINS_CLOSES_WIDE_TRIMMED.csv")
    p.add_argument("--start", type=str, default=None,
                   help="Optional start date (YYYY-MM-DD) for analysis.")
    # BTC signal params
    p.add_argument("--mode", type=str, default="peak_to_trough",
                   choices=["peak_to_trough", "end_to_end"])
    p.add_argument("--min_drop", type=float, default=0.03,
                   help="Minimum BTC drop threshold, e.g. 0.03 = 3%.")
    p.add_argument("--win_min", type=int, default=1,
                   help="Minimum BTC window size (days).")
    p.add_argument("--win_max", type=int, default=5,
                   help="Maximum BTC window size (days).")
    p.add_argument("--cooldown", type=int, default=5,
                   help="Cooldown days between BTC signals.")
    # Trade params
    p.add_argument("--hold", type=int, default=7,
                   help="Holding period (days).")
    p.add_argument("--entry_delay", type=int, default=1,
                   help="Days after BTC signal to enter (0 = same close).")
    p.add_argument("--fee_bps", type=float, default=5.0,
                   help="One-way fee (bps).")
    p.add_argument("--slip_bps", type=float, default=0.0,
                   help="One-way slippage (bps).")
    p.add_argument("--start_capital", type=float, default=10_000.0,
                   help="Starting capital per coin.")
    p.add_argument("--position_frac", type=float, default=0.2,
                   help="Fraction of equity allocated per trade (0–1).")
    p.add_argument("--leverage", type=float, default=1.0,
                   help="Leverage multiple on the position.")
    p.add_argument("--outdir", type=str, default="out_alt_from_btc",
                   help="Output directory (summaries + per-coin trades).")
    return p


def main():
    args = build_parser().parse_args()

    wide_path = Path(args.wide)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading wide dataset: {wide_path}")
    df = pd.read_csv(wide_path, parse_dates=["datetime"])
    df = df.set_index("datetime").sort_index()

    # Optional start date
    if args.start is not None:
        start_ts = pd.Timestamp(args.start)
        df = df.loc[start_ts:]
        print(f"⏱  Trimmed to start from {start_ts.date()}")

    # Find BTC column (handles BTC_1D.CSV or BTC)
    btc_candidates = [c for c in df.columns if "BTC" in c.upper()]
    if not btc_candidates:
        raise ValueError(f"No BTC column found in {wide_path}. Columns: {df.columns.tolist()}")
    btc_col = btc_candidates[0]
    print(f"✅ Using BTC column for signals: {btc_col}")

    # Build BTC signals
    btc_close = df[btc_col].astype(float)
    df_sig = make_signals_close_only(
        close=btc_close,
        min_drop=args.min_drop,
        win_min=args.win_min,
        win_max=args.win_max,
        mode=args.mode,
        cooldown_days=args.cooldown,
    )
    sig_series = df_sig["signal"]

    sig_count = int(sig_series.sum())
    first_sig = str(sig_series.index[sig_series][0].date()) if sig_count else "N/A"
    last_sig = str(sig_series.index[sig_series][-1].date()) if sig_count else "N/A"

    print("\n🧪 BTC Signal summary")
    print(f"Mode: {args.mode}")
    print(f"Range: {df_sig.index.min().date()} → {df_sig.index.max().date()}")
    print(f"min_drop: {args.min_drop:.2%} | window: {args.win_min}-{args.win_max} days | cooldown: {args.cooldown}")
    print(f"Signals: {sig_count} | First: {first_sig} | Last: {last_sig}")

    # Backtest each coin
    summary_rows = []
    for col in df.columns:
        close = df[col].astype(float)
        sym = col.replace("_1D.CSV", "").replace(".CSV", "")
        print(f"\n🚀 Backtesting coin: {sym}")

        trades_df, equity_series, metrics = backtest_asset_from_signals(
            close=close,
            signals=sig_series,
            hold_days=args.hold,
            entry_delay_days=args.entry_delay,
            fee_bps=args.fee_bps,
            slippage_bps=args.slip_bps,
            start_capital=args.start_capital,
            position_frac=args.position_frac,
            leverage=args.leverage,
        )

        # Save trades for this coin
        trades_path = out_dir / f"{sym}_trades_from_btc_signals.csv"
        trades_df.to_csv(trades_path, index=False)

        row = {"symbol": sym, **metrics}
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).set_index("symbol").sort_values("CAGR", ascending=False)

    summary_path = out_dir / "per_coin_pnl_summary.csv"
    summary_df.to_csv(summary_path)
    print(f"\n📄 Per-coin PnL summary saved → {summary_path}")

    print("\nTop 5 by CAGR:")
    print(summary_df.head(5))


if __name__ == "__main__":
    main()
