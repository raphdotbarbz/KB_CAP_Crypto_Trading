"""
btc_signals_regime_invert.py
----------------------------
Drop-signal exploration + BTC backtest that automatically INVERTS the trade direction in Bear regimes.

Input CSV can be either:
  A) raw OHLCV with unix time:
       time,open,high,low,close,Volume
  B) your labeled file (recommended):
       time,open,high,low,close,...,dt_utc,dt,market_cycle,regime

Behavior:
  - Build the SAME drop-based signals on close-only series.
  - When a trade is entered:
      * if regime == "Bull" -> go LONG
      * if regime == "Bear" -> go SHORT (inverted)
      * else -> LONG by default (configurable)
  - Holding/fees/stop-loss are applied symmetrically for longs/shorts.

Example:
  python btc_signals_regime_invert.py --file BTC_labeled.csv --mode peak_to_trough \
    --min_drop 0.10 --win_min 1 --win_max 5 --cooldown 2 --start 2014-01-01 \
    --hold 7 --entry_delay 1 --fee_bps 5 --slip_bps 0 \
    --start_capital 10000 --position_frac 0.10 --stop_loss 0.15 --leverage 1.0 \
    --plot --save_signals --save_series
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------
# Time parsing
# -----------------------
def detect_unix_unit(values: pd.Series) -> str:
    """Heuristic: unix ms are ~13 digits, unix seconds ~10 digits."""
    x = pd.to_numeric(values, errors="coerce").dropna()
    if x.empty:
        return "s"
    return "ms" if x.median() > 1e12 else "s"


# -----------------------
# Optional cycle labeling (fallback)
# -----------------------
def label_market_cycle(dt: pd.Series) -> pd.DataFrame:
    """
    Labels market_cycle + regime using the provided bull/bear intervals.
    Uses start-inclusive, end-exclusive: start <= dt < end
    """
    end_ongoing = dt.max()
    periods = [
        ("BTC Bull Run 1",             "2009-10-05", "2011-06-08", "Bull"),
        ("BTC Bear Market 1",          "2011-06-08", "2011-11-18", "Bear"),
        ("BTC Bull Run 2",             "2011-11-18", "2013-11-29", "Bull"),
        ("BTC Bear Market 2",          "2013-11-29", "2015-01-14", "Bear"),
        ("BTC Bull Run 3",             "2015-01-14", "2017-12-17", "Bull"),
        ("BTC Bear Market 3",          "2017-12-17", "2018-12-15", "Bear"),
        ("BTC Bull Run 4",             "2018-12-15", "2021-11-10", "Bull"),
        ("BTC Bear Market 4",          "2021-11-10", "2022-11-21", "Bear"),
        ("MOST RECENT BULL (ONGOING)", "2022-11-21", end_ongoing,  "Bull"),
    ]

    conds, choices_cycle, choices_regime = [], [], []
    for label, start, end, reg in periods:
        s = pd.to_datetime(start)
        e = pd.to_datetime(end) if not isinstance(end, pd.Timestamp) else end
        conds.append((dt >= s) & (dt < e))
        choices_cycle.append(label)
        choices_regime.append(reg)

    market_cycle = np.select(conds, choices_cycle, default="Unlabeled / Outside range")
    regime = np.select(conds, choices_regime, default="Other")
    return pd.DataFrame({"market_cycle": market_cycle, "regime": regime}, index=dt.index)


# -----------------------
# Loading
# -----------------------
def load_btc_csv(path: Path) -> pd.DataFrame:
    """
    Load BTC CSV and return DataFrame indexed by UTC-naive datetime with:
      - close
      - regime (Bull/Bear/Other)
      - market_cycle (optional)
    Accepts unix seconds OR ms in 'time' column.
    """
    df = pd.read_csv(path)

    # normalize column names
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})

    if "time" not in df.columns or "close" not in df.columns:
        raise ValueError(f"CSV must contain at least 'time' and 'close'. Got: {df.columns.tolist()}")

    # parse time
    unit = detect_unix_unit(df["time"])
    dt_utc = pd.to_datetime(pd.to_numeric(df["time"], errors="coerce"), unit=unit, errors="coerce", utc=True)
    dt = dt_utc.dt.tz_convert(None)  # tz-naive UTC

    df["dt_utc"] = dt_utc
    df["dt"] = dt
    df = df.set_index("dt").sort_index()

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])

    # regime / market_cycle
    if "regime" in df.columns:
        df["regime"] = df["regime"].astype(str).str.strip().str.title()  # "Bear"/"Bull"
        df.loc[~df["regime"].isin(["Bull", "Bear"]), "regime"] = "Other"
    elif "market_cycle" in df.columns:
        mc = df["market_cycle"].astype(str)
        df["regime"] = np.where(mc.str.contains("Bear", case=False, na=False), "Bear",
                         np.where(mc.str.contains("Bull", case=False, na=False), "Bull", "Other"))
    else:
        # fallback: label from the hard-coded intervals
        lab = label_market_cycle(df.index.to_series())
        df["market_cycle"] = lab["market_cycle"].values
        df["regime"] = lab["regime"].values

    # ensure market_cycle exists (optional)
    if "market_cycle" not in df.columns:
        df["market_cycle"] = ""

    return df[["close", "regime", "market_cycle"]]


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
    Returns DataFrame with: close, signal(bool), drop_best(float), window_best(int)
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
# Backtest with regime inversion
# -----------------------
def backtest_btc_from_signals_regime_invert(
    close: pd.Series,
    regime: pd.Series,
    signals: pd.Series,
    hold_days: int = 7,
    entry_delay_days: int = 1,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    start_capital: float = 10_000.0,
    position_frac: float = 0.10,
    stop_loss: float = 0.15,
    leverage: float = 1.0,
    other_regime_side: str = "long",  # "long" or "short"
    exit_on_regime_flip: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Same mechanics as your original, but direction depends on regime at ENTRY:
      - Bull => LONG (direction=+1)
      - Bear => SHORT (direction=-1)
      - Other => configurable

    Return while in position:
      equity *= (1 + direction * position_frac * leverage * daily_return)

    Stop check:
      lev_move = leverage * direction * (close/entry - 1)
      stop_hit if lev_move <= -stop_loss
    """
    s = close.sort_index().astype(float)
    idx = s.index
    daily_r = s.pct_change().fillna(0.0)

    reg = regime.reindex(idx).fillna("Other").astype(str).str.title()
    sig = signals.reindex(idx).fillna(False).astype(bool)

    fee_frac = (fee_bps + slippage_bps) / 1e4
    fee_one_way_on_equity = fee_frac * position_frac * leverage

    equity = pd.Series(start_capital, index=idx, dtype=float)

    # schedule entries: signal + delay
    sig_dates = list(sig.index[sig])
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
    direction = 0  # +1 long, -1 short
    entry_regime = None
    entry_idx_ptr = 0

    trades = []

    def regime_to_direction(r: str) -> int:
        if r == "Bear":
            return -1
        if r == "Bull":
            return +1
        return +1 if other_regime_side.lower() == "long" else -1

    for i, dt in enumerate(idx):
        if i > 0:
            equity.iloc[i] = equity.iloc[i - 1]

        # Enter
        if (not in_pos) and entry_idx_ptr < len(desired_entries) and desired_entries[entry_idx_ptr] == dt:
            in_pos = True
            entry_dt = dt
            entry_px = float(s.loc[dt])
            exit_target = next_index(idx, dt + pd.Timedelta(days=hold_days))

            entry_regime = str(reg.loc[dt])
            direction = regime_to_direction(entry_regime)

            # Entry fee
            equity.iloc[i] *= (1.0 - fee_one_way_on_equity)
            eq_entry = equity.iloc[i]
            entry_idx_ptr += 1

        # Apply return after entry day
        if in_pos and dt > entry_dt:
            equity.iloc[i] *= (1.0 + direction * position_frac * leverage * daily_r.loc[dt])

        # Exit logic
        if in_pos:
            coin_gross = (s.loc[dt] / entry_px) - 1.0
            lev_move = leverage * direction * coin_gross

            time_up = (exit_target is not None and dt >= exit_target)
            stop_hit = (lev_move <= -float(stop_loss))

            flip_exit = False
            if exit_on_regime_flip and entry_regime in ("Bull", "Bear"):
                cur_reg = str(reg.loc[dt])
                if cur_reg in ("Bull", "Bear") and cur_reg != entry_regime:
                    flip_exit = True

            if stop_hit or time_up or flip_exit:
                # Exit fee
                equity.iloc[i] *= (1.0 - fee_one_way_on_equity)

                exit_dt = dt
                exit_px = float(s.loc[dt])

                position_net = lev_move
                position_net_after_fees = (1.0 + position_net) * (1.0 - 2 * fee_one_way_on_equity) - 1.0
                R = position_net_after_fees / float(stop_loss) if stop_loss > 0 else np.nan
                pnl_usd = equity.loc[dt] - (eq_entry if eq_entry is not None else equity.loc[dt])

                trades.append({
                    "entry_dt": entry_dt, "exit_dt": exit_dt,
                    "entry_px": entry_px, "exit_px": exit_px,
                    "side": "LONG" if direction == 1 else "SHORT",
                    "entry_regime": entry_regime,
                    "exit_regime": str(reg.loc[dt]),
                    "exit_reason": ("STOP" if stop_hit else ("FLIP" if flip_exit else "TIME")),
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
                direction = 0
                entry_regime = None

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

    # Trade stats
    n_trades = int(len(trades_df))
    wins = trades_df["position_net_after_fees"] > 0 if n_trades else pd.Series(dtype=bool)
    hit_rate = float(wins.mean()) if n_trades else np.nan
    gross_win = float(trades_df.loc[wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    gross_loss = float(-trades_df.loc[~wins, "position_net_after_fees"].sum()) if n_trades else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else np.nan)

    avg_R = float(trades_df["R_multiple"].mean()) if n_trades else np.nan
    avg_win_R = float(trades_df.loc[wins, "R_multiple"].mean()) if n_trades and wins.any() else np.nan
    avg_loss_R = float(trades_df.loc[~wins, "R_multiple"].mean()) if n_trades and (~wins).any() else np.nan

    # Breakdown by entry_regime & side
    breakdown = {}
    if n_trades:
        for key, g in trades_df.groupby(["entry_regime", "side"], dropna=False):
            er, side = key
            w = g["position_net_after_fees"] > 0
            breakdown[f"{er}_{side}"] = {
                "n_trades": int(len(g)),
                "hit_rate": float(w.mean()) if len(g) else np.nan,
                "avg_R": float(g["R_multiple"].mean()) if len(g) else np.nan,
                "sum_position_net_after_fees": float(g["position_net_after_fees"].sum()) if len(g) else 0.0,
            }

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
        "position_frac": float(position_frac),
        "leverage": float(leverage),
        "stop_loss": float(stop_loss),
        "breakdown_by_entry_regime_and_side": breakdown,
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
    plt.title("Strategy Equity (Regime Inversion)")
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
    p = argparse.ArgumentParser(description="BTC drop signals + backtest that shorts in Bear regimes.")
    p.add_argument("--file", type=str, required=True, help="Path to BTC CSV (must include time, close; optionally regime).")

    # Signal params
    p.add_argument("--mode", type=str, default="peak_to_trough", choices=["peak_to_trough", "end_to_end"])
    p.add_argument("--min_drop", type=float, default=0.10)
    p.add_argument("--win_min", type=int, default=1)
    p.add_argument("--win_max", type=int, default=5)
    p.add_argument("--cooldown", type=int, default=2)
    p.add_argument("--start", type=str, default=None, help="YYYY-MM-DD start filter (optional).")
    p.add_argument("--end", type=str, default=None, help="YYYY-MM-DD end filter (optional).")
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

    # Regime behavior
    p.add_argument("--other_regime_side", type=str, default="long", choices=["long", "short"],
                   help="If regime is not Bull/Bear, choose trade side for entries.")
    p.add_argument("--exit_on_regime_flip", action="store_true",
                   help="If in Bull/Bear trade and regime flips mid-trade, exit immediately at that day's close.")

    # Outputs
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save_signals", action="store_true")
    p.add_argument("--save_series", action="store_true")
    p.add_argument("--outdir", type=str, default="out_btc_regime_invert")

    return p


def main():
    args = build_parser().parse_args()
    file_path = Path(args.file)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading {file_path} …")
    df = load_btc_csv(file_path)

    # Date filters
    if args.start:
        df = df.loc[pd.Timestamp(args.start):]
    if args.end:
        df = df.loc[:pd.Timestamp(args.end)]
    if df.empty:
        raise ValueError("No data after applying date filters.")

    close = df["close"]
    regime = df["regime"]

    # Signals
    df_sig = make_signals_close_only(
        close=close,
        min_drop=args.min_drop,
        win_min=args.win_min,
        win_max=args.win_max,
        mode=args.mode,
        cooldown_days=args.cooldown,
    )
    df_sig = add_rebound_metrics(df_sig, args.rebound_days)

    # Attach regime info (useful for exports/inspection)
    df_sig["regime"] = regime.reindex(df_sig.index).fillna("Other")

    sig_count = int(df_sig["signal"].sum())
    print("\n🧪 Signal summary")
    print(f"Mode: {args.mode}")
    print(f"Range: {df_sig.index.min().date()} → {df_sig.index.max().date()}")
    print(f"min_drop: {args.min_drop:.2%} | window: {args.win_min}-{args.win_max} | cooldown: {args.cooldown}")
    print(f"Signals: {sig_count}")

    tag = (
        f"{args.mode}_drop{int(args.min_drop*100)}_w{args.win_min}-{args.win_max}_cd{args.cooldown}"
        f"_hold{args.hold}_ed{args.entry_delay}_cap{int(args.start_capital)}_pf{int(args.position_frac*100)}"
        f"_sl{int(args.stop_loss*100)}_lev{args.leverage:g}_flip{int(args.exit_on_regime_flip)}"
    )

    # Save signals (signal dates only)
    if args.save_signals and sig_count:
        out_csv = out_dir / f"BTC_signals_{tag}.csv"
        cols = ["close", "regime", "drop_best", "window_best"] + [c for c in df_sig.columns if c.startswith("fwd_")]
        df_sig.loc[df_sig["signal"], cols].reset_index(names="datetime").to_csv(out_csv, index=False)
        print(f"💾 Saved signal dates → {out_csv}")

    # Save full series
    if args.save_series:
        out_series = out_dir / f"BTC_signal_series_{tag}.csv"
        df_sig.reset_index(names="datetime").to_csv(out_series, index=False)
        print(f"💾 Saved full series → {out_series}")

    # Backtest (LONG in Bull, SHORT in Bear)
    trades_df, equity_df, summary = backtest_btc_from_signals_regime_invert(
        close=close,
        regime=regime,
        signals=df_sig["signal"],
        hold_days=args.hold,
        entry_delay_days=args.entry_delay,
        fee_bps=args.fee_bps,
        slippage_bps=args.slip_bps,
        start_capital=args.start_capital,
        position_frac=args.position_frac,
        stop_loss=args.stop_loss,
        leverage=args.leverage,
        other_regime_side=args.other_regime_side,
        exit_on_regime_flip=args.exit_on_regime_flip,
    )

    trades_path = out_dir / f"BTC_trades_{tag}.csv"
    equity_path = out_dir / f"BTC_equity_{tag}.csv"
    trades_df.to_csv(trades_path, index=False)
    equity_df.to_csv(equity_path)
    print(f"\n📊 Backtest summary:")
    for k, v in summary.items():
        if k == "breakdown_by_entry_regime_and_side":
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    - {kk}: {vv}")
            continue
        if isinstance(v, float):
            print(f"  {k:>16}: {v:.6g}")
        else:
            print(f"  {k:>16}: {v}")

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
