"""
btc_long_v2.py
--------------
Long-only signal exploration + BTC backtest on a single BTC CSV with schema:
time,open,high,low,close,Volume  (time is Unix seconds OR ms)

Adds:
  - auto-detect unix unit (s/ms)
  - per-signal testing window metrics: MFE/MAE over forward days [test_min, test_max]
  - optional date filtering: --start / --end
  - signal_kind: drop (buy dips) or rise

Example:
  python btc_long_v2.py --file BTC_1D.csv --signal_kind drop \
    --min_move 0.10 --win_min 1 --win_max 5 --cooldown 2 --start 2020-01-01 \
    --hold 7 --entry_delay 1 --fee_bps 5 --slip_bps 0 \
    --start_capital 10000 --position_frac 0.10 --stop_loss 0.15 --leverage 1 \
    --test_window 1 14 --rebound_days 3 5 10 --plot --save_signals --save_series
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
def _detect_unix_unit(time_col: pd.Series) -> str:
    x = pd.to_numeric(time_col, errors="coerce").dropna()
    if x.empty:
        return "s"
    # ms timestamps are typically 13 digits; seconds 10 digits
    return "ms" if x.median() > 1e12 else "s"


def load_btc_csv(path: Path, time_unit: str = "auto") -> pd.DataFrame:
    """Return DataFrame indexed by UTC-naive datetime with a 'close' column."""
    df = pd.read_csv(path)
    cols = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols)

    need = {"time", "close"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV must contain {need}, got {df.columns.tolist()}")

    if time_unit == "auto":
        unit = _detect_unix_unit(df["time"])
    elif time_unit in ("s", "ms"):
        unit = time_unit
    else:
        raise ValueError("time_unit must be 'auto', 's', or 'ms'")

    dt = pd.to_datetime(pd.to_numeric(df["time"], errors="coerce"), unit=unit, utc=True, errors="coerce").dt.tz_localize(None)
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
    min_move: float,
    win_min: int,
    win_max: int,
    mode: str = "peak_to_trough",
    signal_kind: str = "drop",         # "drop" or "rise"
    cooldown_days: int = 2,
) -> pd.DataFrame:
    """
    Returns DataFrame with: close, signal(bool), move_best(float), window_best(int)

    mode:
      - 'end_to_end'    : ret_N = close/close.shift(N) - 1
      - 'peak_to_trough': for drop uses rolling max; for rise uses rolling min
    signal_kind:
      - 'drop': trigger when move_best <= -min_move
      - 'rise': trigger when move_best >= +min_move
    """
    s = close.sort_index().astype(float)
    idx = s.index
    Ns = list(range(int(win_min), int(win_max) + 1))

    moves_per_N = {}

    if mode == "end_to_end":
        for N in Ns:
            moves_per_N[N] = s.pct_change(N)

    elif mode == "peak_to_trough":
        s_shift = s.shift(1)

        if signal_kind == "drop":
            # drawdown vs rolling max (peak -> current)
            for N in Ns:
                roll_max = s_shift.rolling(window=N, min_periods=N).max()
                moves_per_N[N] = s / roll_max - 1.0
        elif signal_kind == "rise":
            # run-up vs rolling min (trough -> current)
            for N in Ns:
                roll_min = s_shift.rolling(window=N, min_periods=N).min()
                moves_per_N[N] = s / roll_min - 1.0
        else:
            raise ValueError("signal_kind must be 'drop' or 'rise'")
    else:
        raise ValueError("mode must be 'end_to_end' or 'peak_to_trough'")

    moves = pd.DataFrame(moves_per_N, index=idx)

    if signal_kind == "drop":
        move_best = moves.min(axis=1)
        window_best = moves.idxmin(axis=1).astype("Int64")
        signal_raw = move_best <= -float(min_move)
    else:
        move_best = moves.max(axis=1)
        window_best = moves.idxmax(axis=1).astype("Int64")
        signal_raw = move_best >= +float(min_move)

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

    return pd.DataFrame(
        {"close": s, "signal": signal.astype(bool), "move_best": move_best, "window_best": window_best},
        index=idx,
    )


# -----------------------
# Per-signal testing window (MFE/MAE)
# -----------------------
def add_test_window_metrics(
    df_sig: pd.DataFrame,
    test_min: int,
    test_max: int,
    direction: int,  # +1 long, -1 short
) -> pd.DataFrame:
    """
    Adds (for SIGNAL rows) performance over forward window [test_min, test_max] days:

      - test_mfe: max favorable excursion (direction-adjusted)
      - test_mae: max adverse excursion (direction-adjusted)
      - test_best_day: k that produced mfe
      - test_worst_day: k that produced mae

    direction-adjusted return at k:
      dir_ret(k) = direction * (close[t+k]/close[t] - 1)
    """
    out = df_sig.copy()
    out["test_mfe"] = np.nan
    out["test_mae"] = np.nan
    out["test_best_day"] = np.nan
    out["test_worst_day"] = np.nan

    if test_min is None or test_max is None:
        return out
    test_min = int(test_min)
    test_max = int(test_max)
    if test_min < 1 or test_max < test_min:
        raise ValueError("test_window must be: min>=1 and max>=min")

    close_arr = out["close"].to_numpy(dtype=float)
    sig_idx = np.where(out["signal"].to_numpy(dtype=bool))[0]

    for i in sig_idx:
        base = close_arr[i]
        j0 = i + test_min
        j1 = i + test_max
        if j0 >= len(close_arr):
            continue
        future = close_arr[j0 : min(j1, len(close_arr) - 1) + 1]
        if future.size == 0 or not np.isfinite(base) or base == 0:
            continue

        ret = future / base - 1.0
        dir_ret = direction * ret

        mfe = float(np.nanmax(dir_ret))
        mae = float(np.nanmin(dir_ret))
        best_k = test_min + int(np.nanargmax(dir_ret))
        worst_k = test_min + int(np.nanargmin(dir_ret))

        out.iloc[i, out.columns.get_loc("test_mfe")] = mfe
        out.iloc[i, out.columns.get_loc("test_mae")] = mae
        out.iloc[i, out.columns.get_loc("test_best_day")] = best_k
        out.iloc[i, out.columns.get_loc("test_worst_day")] = worst_k

    return out


# -----------------------
# Rebound quality (specific horizons)
# -----------------------
def add_rebound_metrics(df_sig: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Forward returns from SIGNAL DAY close: fwd_{k}d = close[t+k]/close[t] - 1."""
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
# Backtest (LONG)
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
    direction: int = +1,  # LONG = +1
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Daily simulation with compounding equity & leverage.

    Apply daily returns while in position:
      equity *= (1 + direction * position_frac * leverage * daily_return)

    Stop check (direction-aware):
      lev_move = leverage * direction * (close/entry - 1) <= -stop_loss
    """
    s = close.sort_index().astype(float)
    idx = s.index
    daily_r = s.pct_change().fillna(0.0)

    fee_frac = (fee_bps + slippage_bps) / 1e4
    fee_one_way_on_equity = fee_frac * position_frac * leverage

    equity = pd.Series(start_capital, index=idx, dtype=float)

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

        if (not in_pos) and entry_idx_ptr < len(desired_entries) and desired_entries[entry_idx_ptr] == dt:
            in_pos = True
            entry_dt = dt
            entry_px = float(s.loc[dt])
            exit_target = next_index(idx, dt + pd.Timedelta(days=hold_days))

            equity.iloc[i] *= (1.0 - fee_one_way_on_equity)
            eq_entry = equity.iloc[i]
            entry_idx_ptr += 1

        if in_pos and dt > entry_dt:
            equity.iloc[i] *= (1.0 + direction * position_frac * leverage * daily_r.loc[dt])

        if in_pos:
            coin_gross = (s.loc[dt] / entry_px) - 1.0
            lev_move = leverage * direction * coin_gross
            time_up = (exit_target is not None and dt >= exit_target)
            stop_hit = (lev_move <= -float(stop_loss))

            if stop_hit or time_up:
                equity.iloc[i] *= (1.0 - fee_one_way_on_equity)

                exit_dt = dt
                exit_px = float(s.loc[dt])

                position_net = lev_move
                position_net_after_fees = (1.0 + position_net) * (1.0 - 2 * fee_one_way_on_equity) - 1.0
                R = position_net_after_fees / float(stop_loss) if stop_loss > 0 else np.nan
                pnl_usd = equity.loc[dt] - (eq_entry if eq_entry is not None else equity.loc[dt])

                trades.append({
                    "entry_dt": entry_dt, "exit_dt": exit_dt,
                    "side": "LONG" if direction == 1 else "SHORT",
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

    n_trades = int(len(trades_df))
    wins = trades_df["position_net_after_fees"] > 0 if n_trades else pd.Series(dtype=bool)
    hit_rate = float(wins.mean()) if n_trades else np.nan
    gross_win = float(trades_df.loc[wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    gross_loss = float(-trades_df.loc[~wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else np.nan)

    avg_R = float(trades_df["R_multiple"].mean()) if n_trades else np.nan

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
        "position_frac": float(position_frac),
        "leverage": float(leverage),
        "stop_loss": float(stop_loss),
        "direction": int(direction),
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
    plt.title("Strategy Equity")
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
    p = argparse.ArgumentParser(description="BTC signals + LONG backtest + per-signal test window.")
    p.add_argument("--file", type=str, required=True)

    # time parsing
    p.add_argument("--time_unit", type=str, default="auto", choices=["auto", "s", "ms"])

    # Signal params
    p.add_argument("--mode", type=str, default="peak_to_trough", choices=["peak_to_trough", "end_to_end"])
    p.add_argument("--signal_kind", type=str, default="drop", choices=["drop", "rise"])
    p.add_argument("--min_move", "--min_drop", type=float, default=0.10,
                   help="Move threshold: 0.10 = 10%%. Alias: --min_drop")
    p.add_argument("--win_min", type=int, default=1)
    p.add_argument("--win_max", type=int, default=5)
    p.add_argument("--cooldown", type=int, default=2)
    p.add_argument("--start", type=str, default=None)
    p.add_argument("--end", type=str, default=None)

    # Per-signal testing window
    p.add_argument("--test_window", type=int, nargs=2, default=None,
                   metavar=("MIN_DAYS", "MAX_DAYS"),
                   help="Per-signal forward test window (e.g., 1 14). Adds MFE/MAE columns for signal rows.")

    # Rebound horizons (optional)
    p.add_argument("--rebound_days", type=int, nargs="*", default=[3, 5, 10])

    # Backtest params
    p.add_argument("--hold", type=int, default=7)
    p.add_argument("--entry_delay", type=int, default=1)
    p.add_argument("--fee_bps", type=float, default=5.0)
    p.add_argument("--slip_bps", type=float, default=0.0)
    p.add_argument("--start_capital", type=float, default=10_000.0)
    p.add_argument("--position_frac", type=float, default=0.10)
    p.add_argument("--stop_loss", type=float, default=0.15)
    p.add_argument("--leverage", type=float, default=1.0)

    # Outputs
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save_signals", action="store_true")
    p.add_argument("--save_series", action="store_true")
    p.add_argument("--outdir", type=str, default="out_btc_long_v2")
    return p


def main():
    args = build_parser().parse_args()

    file_path = Path(args.file)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading {file_path} …")
    df = load_btc_csv(file_path, time_unit=args.time_unit)

    if args.start:
        df = df.loc[pd.Timestamp(args.start):]
    if args.end:
        df = df.loc[:pd.Timestamp(args.end)]
    if df.empty:
        raise ValueError("No data after applying --start/--end filters.")

    close = df["close"]

    df_sig = make_signals_close_only(
        close=close,
        min_move=args.min_move,
        win_min=args.win_min,
        win_max=args.win_max,
        mode=args.mode,
        signal_kind=args.signal_kind,
        cooldown_days=args.cooldown,
    )

    df_sig = add_rebound_metrics(df_sig, args.rebound_days)

    # Per-signal test window metrics (LONG direction = +1)
    if args.test_window is not None:
        test_min, test_max = args.test_window
        df_sig = add_test_window_metrics(df_sig, test_min, test_max, direction=+1)

    sig_mask = df_sig["signal"]
    sig_count = int(sig_mask.sum())
    first_sig = str(df_sig.index[sig_mask][0].date()) if sig_count else "N/A"
    last_sig = str(df_sig.index[sig_mask][-1].date()) if sig_count else "N/A"

    print("\n🧪 Signal summary")
    print(f"Mode: {args.mode} | signal_kind: {args.signal_kind}")
    print(f"Range: {df_sig.index.min().date()} → {df_sig.index.max().date()}")
    print(f"min_move: {args.min_move:.2%} | window: {args.win_min}-{args.win_max} | cooldown: {args.cooldown}")
    print(f"Signals: {sig_count} | First: {first_sig} | Last: {last_sig}")

    tag = (
        f"LONG_{args.mode}_{args.signal_kind}_m{int(args.min_move*100)}"
        f"_w{args.win_min}-{args.win_max}_cd{args.cooldown}"
        f"_hold{args.hold}_ed{args.entry_delay}"
        f"_cap{int(args.start_capital)}_pf{int(args.position_frac*100)}"
        f"_sl{int(args.stop_loss*100)}_lev{args.leverage:g}"
    )
    if args.test_window is not None:
        tag += f"_tw{args.test_window[0]}-{args.test_window[1]}"

    if args.save_signals and sig_count:
        out_csv = out_dir / f"BTC_signals_{tag}.csv"
        cols = ["close", "move_best", "window_best"] + [c for c in df_sig.columns if c.startswith("fwd_")]
        if "test_mfe" in df_sig.columns:
            cols += ["test_mfe", "test_mae", "test_best_day", "test_worst_day"]
        df_sig.loc[sig_mask, cols].reset_index(names="datetime").to_csv(out_csv, index=False)
        print(f"💾 Saved signal dates → {out_csv}")

    if args.save_series:
        out_series = out_dir / f"BTC_signal_series_{tag}.csv"
        df_sig.reset_index(names="datetime").to_csv(out_series, index=False)
        print(f"💾 Saved full series → {out_series}")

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
        direction=+1,
    )

    trades_path = out_dir / f"BTC_trades_{tag}.csv"
    equity_path = out_dir / f"BTC_equity_{tag}.csv"
    trades_df.to_csv(trades_path, index=False)
    equity_df.to_csv(equity_path)

    print(f"\n📊 Backtest summary:")
    for k, v in summary.items():
        print(f"  {k:>16}: {v:.6g}" if isinstance(v, float) else f"  {k:>16}: {v}")
    print(f"💾 Saved trades → {trades_path}")
    print(f"💾 Saved equity → {equity_path}")

    if args.plot:
        sig_png = out_dir / f"BTC_signals_{tag}.png"
        eq_png = out_dir / f"BTC_equity_{tag}.png"
        plot_btc_with_signals(df_sig, sig_png)
        plot_equity(equity_df, eq_png)
        print(f"🖼️ Saved signal plot → {sig_png}")
        print(f"🖼️ Saved equity plot → {eq_png}")


if __name__ == "__main__":
    main()
