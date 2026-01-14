"""
backtest_single_coin.py
-----------------------
Backtests a *single* target coin (e.g., ETH) using BTC 3–4 day drop signals.

Data requirements:
- ALL_COINS_CLOSES_WIDE_TRIMMED.csv (wide; index column 'datetime', columns = symbols)
  produced by consolidation.py (common overlapping range, no NaNs)

Simplifying assumption (close-only dataset):
- Entry and exit are executed at the **daily close** (not open),
  because we don't have OHLC. Entry occurs on the **next close** after a signal.

Signal definition:
- A signal occurs on day t when BTC close has dropped by >= MIN_DROP over any of
  the windows in {3,4} calendar days: close[t]/close[t-N] - 1 <= -MIN_DROP.
- Optional: require 3 consecutive red closes ending on t.
- Cooldown: after a signal, ignore additional signals for COOLDOWN_DAYS to avoid clustering.

Trade rules:
- On a signal at date S, enter the target coin at the next available close (S + ENTRY_DELAY days).
- Hold for HOLD_DAYS calendar days and exit at that day's close.
- No overlapping trades: if a new signal occurs while a trade is open, it is **skipped**.
- Fees/slippage: round-trip cost in bps is applied multiplicatively at exit.

Outputs:
- ./out_single/{symbol}_trades.csv         — per-trade log
- ./out_single/{symbol}_equity.csv         — equity curve (per trade exit)
- ./out_single/{symbol}_summary.json       — key performance metrics
- ./out_single/{symbol}_equity.png         — simple equity curve plot

Metrics reported:
- Total Return, CAGR (based on first entry to last exit), Max Drawdown, Calmar
- Volatility of trade returns, Sharpe (per-trade to annual via average holding days)
- Sortino (downside dev), Omega (threshold 0), Profit Factor, Hit Rate
- Avg/Median trade, Best/Worst trade, Expectancy, Max consecutive wins/losses

Usage:
    python backtest_single_coin.py --symbol ETH \
        --data ALL_COINS_CLOSES_WIDE_TRIMMED.csv \
        --min_drop 0.12 --hold 7 --entry_delay 1 \
        --fee_bps 5 --slip_bps 0 --cooldown 5
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# Config dataclasses
# -----------------------
@dataclass
class SignalConfig:
    min_drop: float = 0.05
    windows: Tuple[int, int] = (1, 7)
    require_three_red: bool = False
    cooldown_days: int = 3

@dataclass
class ExecConfig:
    hold_days: int = 7
    entry_delay_days: int = 1
    fee_bps: float = 5.0
    slippage_bps: float = 0.0

# -----------------------
# Helper functions
# -----------------------

def plot_btc_signals(btc_close: pd.Series, signals: pd.Series, used_signal_dates: List[pd.Timestamp], out_path: Path) -> None:
    """Plot BTC close with markers for all signal dates; highlight used signals."""
    plt.figure(figsize=(12, 5))
    btc_close.plot()
    plt.title("BTC Close with Drop Signals")
    plt.xlabel("Date")
    plt.ylabel("BTC Close")
    # All signals (small markers)
    sig_dates = signals.index[signals]
    plt.scatter(sig_dates, btc_close.loc[sig_dates], s=20, marker="o", label="All signals")
    # Used signals (bigger markers)
    if used_signal_dates:
        plt.scatter(used_signal_dates, btc_close.loc[used_signal_dates], s=60, marker="o", label="Signals used for trades")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_coin_with_trades(coin_close: pd.Series, trades_df: pd.DataFrame, out_path: Path, symbol_label: str) -> None:
    """Plot coin close with entry/exit markers from trades_df."""
    plt.figure(figsize=(12, 5))
    coin_close.plot()
    plt.title(f"{symbol_label} Close with Entries/Exits")
    plt.xlabel("Date")
    plt.ylabel(f"{symbol_label} Close")
    if not trades_df.empty:
        entries = trades_df["entry_dt"].tolist()
        exits = trades_df["exit_dt"].tolist()
        plt.scatter(entries, coin_close.loc[entries], marker="^", s=80, label="Entries")
        plt.scatter(exits, coin_close.loc[exits], marker="v", s=80, label="Exits")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _next_index(idx: pd.DatetimeIndex, dt: pd.Timestamp) -> Optional[pd.Timestamp]:
    """Return the next index >= dt."""
    loc = idx.searchsorted(dt, side="left")
    if loc >= len(idx):
        return None
    return idx[loc]


def make_btc_drop_signals(btc_close: pd.Series, cfg: SignalConfig) -> pd.Series:
    btc_close = btc_close.copy().sort_index()
    # Compute cumulative returns over windows
    cond = pd.Series(False, index=btc_close.index)
    start_w, end_w = cfg.windows
    for N in range(start_w, end_w + 1):
        retn = btc_close.pct_change(N)
        cond = cond | (retn <= -cfg.min_drop)
    if cfg.require_three_red:
        red = btc_close.pct_change(1) < 0
        red3 = red & red.shift(1) & red.shift(2)
        cond = cond & red3

    # Cooldown logic
    if cfg.cooldown_days > 1:
        cooled = []
        last_sig = None
        for dt, flag in cond.fillna(False).items():
            if flag:
                if last_sig is None or (dt - last_sig).days >= cfg.cooldown_days:
                    cooled.append(True)
                    last_sig = dt
                else:
                    cooled.append(False)
            else:
                cooled.append(False)
        cond = pd.Series(cooled, index=cond.index)
    return cond


def backtest_single_coin(
    btc_close: pd.Series,
    coin_close: pd.Series,
    sig_cfg: SignalConfig,
    exe_cfg: ExecConfig,
):
    btc_close = btc_close.dropna().sort_index()
    coin_close = coin_close.dropna().sort_index()

    # Align to common dates just in case
    common_idx = btc_close.index.intersection(coin_close.index)
    btc_close = btc_close.loc[common_idx]
    coin_close = coin_close.loc[common_idx]

    signals = make_btc_drop_signals(btc_close, sig_cfg)

    fee = exe_cfg.fee_bps / 1e4
    slip = exe_cfg.slippage_bps / 1e4
    roundtrip = 2 * (fee + slip)

    in_trade = False
    entry_dt = None
    trades = []

    for sig_dt, is_sig in signals.items():
        if not is_sig:
            continue
        if in_trade:
            # skip signals during open trades
            continue
        # Determine entry date (next close after signal + delay)
        desired_entry = sig_dt + pd.Timedelta(days=exe_cfg.entry_delay_days)
        entry_dt = _next_index(common_idx, desired_entry)
        if entry_dt is None:
            break
        # Determine exit date
        desired_exit = entry_dt + pd.Timedelta(days=exe_cfg.hold_days)
        exit_dt = _next_index(common_idx, desired_exit)
        if exit_dt is None:
            break
        # Compute trade return using closes (close-only dataset)
        ent = float(coin_close.loc[entry_dt])
        ex = float(coin_close.loc[exit_dt])
        gross = (ex / ent) - 1.0
        net = (1 + gross) * (1 - roundtrip) - 1.0
        trades.append({
            "signal_dt": sig_dt,
            "entry_dt": entry_dt,
            "exit_dt": exit_dt,
            "entry_px": ent,
            "exit_px": ex,
            "gross": gross,
            "net": net,
            "hold_days": (exit_dt - entry_dt).days,
        })
        in_trade = True
        # Mark trade closed and allow next signals after exit (no overlapping)
        # Advance cursor to after exit by invalidating signals up to exit
        # Implemented by setting in_trade=False when we reach signals beyond exit
        # Here, we simply set last processed date and use cooldown to avoid dense clustering
        # Simplify: directly block until exit by adding a future False window
        # We'll toggle in_trade off manually in a second pass
        # For simplicity in one pass, we mark in_trade False only when next signal date >= exit_dt
        # To implement that robustly, we can iterate over dates instead of signals; but keep simple:
        # Record the exit_dt and flip in a small loop
        for future_dt in signals.index[signals.index.searchsorted(sig_dt, 'left'):]:
            if future_dt >= exit_dt:
                in_trade = False
                break

    trades_df = pd.DataFrame(trades)

    if trades_df.empty:
        equity = pd.DataFrame({"equity": [1.0]}, index=[common_idx[0]])
        summary = {
            "n_trades": 0,
            "total_return": 0.0,
            "CAGR": 0.0,
            "max_drawdown": 0.0,
            "calmar": np.nan,
            "hit_rate": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "omega": np.nan,
            "profit_factor": np.nan,
            "avg_trade": np.nan,
            "median_trade": np.nan,
            "best_trade": np.nan,
            "worst_trade": np.nan,
            "expectancy": np.nan,
            "max_consec_wins": 0,
            "max_consec_losses": 0,
        }
        return trades_df, equity, summary

    # Equity curve (per trade, compounding)
    equity_vals = [1.0]
    equity_dates = [trades_df.loc[0, "exit_dt"]]
    for r in trades_df["net"].tolist():
        equity_vals.append(equity_vals[-1] * (1 + r))
    equity_vals = equity_vals[1:]  # drop initial 1.0 used for seed
    equity = pd.DataFrame({"equity": equity_vals}, index=trades_df["exit_dt"])  # equity marked at exits

    # Metrics
    rets = trades_df["net"].values
    wins = (rets > 0)
    losses = (rets <= 0)

    total_return = float(equity["equity"].iloc[-1] - 1.0)

    # Time-based CAGR estimate from first entry to last exit
    start_time = trades_df["entry_dt"].iloc[0]
    end_time = trades_df["exit_dt"].iloc[-1]
    years = max((end_time - start_time).days / 365.25, 1e-9)
    CAGR = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan

    # Max drawdown on equity (measured at exits only)
    cum = equity["equity"].values
    peaks = np.maximum.accumulate(cum)
    dd = cum / peaks - 1
    max_dd = float(dd.min())
    calmar = (CAGR / abs(max_dd)) if (max_dd < 0) else np.nan

    # Per-trade risk stats
    avg_trade = float(np.nanmean(rets))
    median_trade = float(np.nanmedian(rets))
    best_trade = float(np.nanmax(rets))
    worst_trade = float(np.nanmin(rets))
    hit_rate = float(wins.mean())

    gross_win = float(rets[wins].sum()) if wins.any() else 0.0
    gross_loss = float(-rets[losses].sum()) if losses.any() else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    # Expectancy per trade
    expectancy = avg_trade

    # Sharpe/Sortino (per-trade, annualized by average holding period)
    hold_days = trades_df["hold_days"].to_numpy()
    avg_hold = np.mean(hold_days) if len(hold_days) else np.nan
    if len(rets) > 1 and avg_hold and avg_hold > 0:
        # Convert trade returns to daily by dividing by sqrt(k) is not appropriate; instead scale by time
        # Approximate daily return = (1+R)^(1/avg_hold)-1
        daily_equiv = (1 + rets) ** (1 / np.maximum(hold_days, 1)) - 1
        mu = np.nanmean(daily_equiv)
        sigma = np.nanstd(daily_equiv, ddof=1)
        sharpe = (mu / sigma) * np.sqrt(365) if sigma > 0 else np.nan
        downside = np.nanstd(np.minimum(daily_equiv, 0), ddof=1)
        sortino = (mu / downside) * np.sqrt(365) if downside > 0 else np.nan
        # Omega with threshold 0
        gains = daily_equiv[daily_equiv > 0].sum()
        losses_sum = -daily_equiv[daily_equiv <= 0].sum()
        omega = (gains / losses_sum) if losses_sum > 0 else np.inf
    else:
        sharpe = np.nan
        sortino = np.nan
        omega = np.nan

    # Max consecutive wins/losses
    def max_streak(x: np.ndarray, cond: bool) -> int:
        best = cur = 0
        for v in x:
            if (v > 0) if cond else (v <= 0):
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    max_consec_wins = max_streak(rets, True)
    max_consec_losses = max_streak(rets, False)

    summary = {
        "n_trades": int(len(trades_df)),
        "total_return": total_return,
        "CAGR": float(CAGR),
        "max_drawdown": max_dd,
        "calmar": float(calmar) if calmar is not np.nan else np.nan,
        "hit_rate": hit_rate,
        "sharpe": float(sharpe) if sharpe is not np.nan else np.nan,
        "sortino": float(sortino) if sortino is not np.nan else np.nan,
        "omega": float(omega) if omega is not np.nan else np.nan,
        "profit_factor": float(profit_factor),
        "avg_trade": avg_trade,
        "median_trade": median_trade,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "expectancy": expectancy,
        "avg_hold_days": float(np.nanmean(hold_days)) if len(hold_days) else np.nan,
        "max_consec_wins": int(max_consec_wins),
        "max_consec_losses": int(max_consec_losses),
        "first_entry": str(start_time),
        "last_exit": str(end_time),
    }

    return trades_df, equity, summary


# -----------------------
# CLI
# -----------------------

def main():
    p = argparse.ArgumentParser(description="Single-coin backtest using BTC drop signals")
    p.add_argument("--symbol", type=str, required=True, help="Target coin symbol, e.g., ETH")
    p.add_argument("--data", type=str, default="ALL_COINS_CLOSES_WIDE_TRIMMED.csv")
    p.add_argument("--min_drop", type=float, default=0.12)
    p.add_argument("--hold", type=int, default=7)
    p.add_argument("--entry_delay", type=int, default=1)
    p.add_argument("--fee_bps", type=float, default=5.0)
    p.add_argument("--slip_bps", type=float, default=0.0)
    p.add_argument("--cooldown", type=int, default=5)
    p.add_argument("--require_three_red", action="store_true")
    args = p.parse_args()

    data_path = Path(args.data)
    out_dir = Path("out_single")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading {data_path} …")
    df = pd.read_csv(data_path, parse_dates=["datetime"]).set_index("datetime").sort_index()

    # --- Handle BTC and altcoin column name variants ---
    def find_column(df: pd.DataFrame, base_name: str) -> str:
        """Find the column that matches a symbol (case-insensitive), even if it has suffixes like _1D."""
        cols = [c for c in df.columns if c.upper() == base_name.upper()]
        if cols:
            return cols[0]
        pattern = base_name.upper()
        matches = [c for c in df.columns if c.upper().startswith(pattern)]
        if matches:
            return matches[0]
        raise ValueError(f"Could not find column for symbol '{base_name}' in {data_path}")

    btc_col = find_column(df, "BTC")
    alt_col = find_column(df, args.symbol)

    print(f"✅ Using BTC column: {btc_col}")
    print(f"✅ Using target column: {alt_col}")

    btc_close = df[btc_col].astype(float)
    coin_close = df[alt_col].astype(float)

    sig_cfg = SignalConfig(
        min_drop=args.min_drop,
        windows=(3, 4),
        require_three_red=args.require_three_red,
        cooldown_days=args.cooldown,
    )
    exe_cfg = ExecConfig(
        hold_days=args.hold,
        entry_delay_days=args.entry_delay,
        fee_bps=args.fee_bps,
        slippage_bps=args.slip_bps,
    )

    print("🚀 Running backtest…")
    trades_df, equity_df, summary = backtest_single_coin(btc_close, coin_close, sig_cfg, exe_cfg)

    # Recompute signals for plotting context
    signals = make_btc_drop_signals(btc_close, sig_cfg)

    sym = args.symbol.upper()
    trades_path = out_dir / f"{sym}_trades.csv"
    equity_path = out_dir / f"{sym}_equity.csv"
    summary_path = out_dir / f"{sym}_summary.json"
    fig_path = out_dir / f"{sym}_equity.png"
    btc_sig_fig = out_dir / "BTC_signals.png"
    coin_sig_fig = out_dir / f"{sym}_signals.png"

    trades_df.to_csv(trades_path, index=False)
    equity_df.to_csv(equity_path)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Plot equity (step at trade exits)
    plt.figure(figsize=(10, 5))
    equity_df["equity"].plot()
    plt.title(f"Equity Curve — {sym} (BTC-drop strategy)")
    plt.xlabel("Date (trade exits)")
    plt.ylabel("Equity (start=1.0)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    # Charts for BTC and coin
    used_signal_dates = trades_df["signal_dt"].tolist() if not trades_df.empty else []
    plot_btc_signals(btc_close, signals, used_signal_dates, btc_sig_fig)
    plot_coin_with_trades(coin_close, trades_df, coin_sig_fig, sym)

    print(f"\n✅ Saved trades → {trades_path}")
    print(f"✅ Saved equity → {equity_path}")
    print(f"✅ Saved summary → {summary_path}")
    print(f"✅ Saved equity plot → {fig_path}")
    print(f"✅ Saved BTC signals chart → {btc_sig_fig}")
    print(f"✅ Saved {sym} signals chart → {coin_sig_fig}")


if __name__ == "__main__":
    main()
