#!/usr/bin/env python3
"""Exploratory screen of single-signal long-only books, before any is pre-registered.

For each candidate signal (computed at the close, so known before the next
open), on each rebalance date: hold the top --top-pct of the universe by
signal (in its a-priori direction), equal weight, for h days, and compare
with the equal-weight universe over the same h days.

Per signal and horizon h it reports:
  - rank IC vs the h-day forward return (t-stat on non-overlapping dates)
  - the long-only book's active return over the universe, annualized, gross
    and net of --commission per unit of turnover, and its information ratio
  - active beta: slope of active return on the universe return. A long-only
    tilt toward high-beta names "wins" in bull markets for that reason alone,
    so also the beta-adjusted alpha (intercept of that regression) and the
    book's own Sharpe next to the universe's.
  - the spread from top to bottom quintile and whether quintiles are monotonic
  - the share of calendar years the net active return was positive

Everything on or after --holdout-start is excluded, including forward returns
that would reach into it, so the hold-out stays untouched for the final test
of whichever signals get pre-registered.

Directions are fixed from the literature, not chosen from this data. With
~20 signals x 3 horizons, a few |t| > 2 results are expected by chance alone;
treat t > 3 as the bar for "worth pre-registering".

Usage:
    python scripts/signal_eda.py
    python scripts/signal_eda.py --universe universes/liquid_top100_2016.txt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.trading.data.storage import DataStore
from src.trading.data.universe import resolve_universe

# name -> (direction, description). Direction +1 = hold the highest values.
SIGNALS = {
    "mom_12_1": (+1, "12-month return skipping the last month"),
    "mom_6_1": (+1, "6-month return skipping the last month"),
    "mom_3m": (+1, "3-month return"),
    "rev_1m": (-1, "1-month return (reversal: hold losers)"),
    "rev_1w": (-1, "1-week return (reversal: hold losers)"),
    "high_52w": (+1, "close / 52-week high (nearer the high)"),
    "trend_200": (+1, "close / 200-day average"),
    "vol_60": (-1, "60-day volatility (low-vol anomaly)"),
    "vol_252": (-1, "1-year volatility (low-vol anomaly)"),
    "beta_252": (-1, "1-year beta to the universe (betting-against-beta)"),
    "idio_vol_63": (-1, "3-month idiosyncratic volatility"),
    "max_ret_21": (-1, "largest daily return in a month (lottery effect)"),
    "dollar_vol": (-1, "1-month median dollar volume (size proxy: smaller)"),
    "volume_surge": (+1, "1-week / 3-month average volume"),
    "rsi_14": (-1, "14-day RSI (overbought → lower)"),
    "bb_percent": (-1, "position in 20-day Bollinger band"),
    "vwap_ratio": (-1, "close / 20-day VWAP"),
    "atr_pct": (-1, "14-day ATR / close"),
}

HORIZONS = [1, 5, 21]
WARMUP = 260  # bars: the longest lookback (252) plus slack


def load_wide(store, symbols, timeframe):
    """Wide date x symbol frames of open/high/low/close/volume."""
    frames = {}
    for sym in symbols:
        path = store.data_dir / timeframe / f"{sym}.parquet"
        if path.exists():
            frames[sym] = pd.read_parquet(path)
    fields = {}
    for col in ["high", "low", "close", "volume"]:
        fields[col] = pd.DataFrame({s: f[col] for s, f in frames.items()}).sort_index()
    return fields


def compute_signals(f):
    close, high, low, volume = f["close"], f["high"], f["low"], f["volume"]
    ret = close.pct_change(fill_method=None)
    mkt = ret.mean(axis=1)

    def rolling_beta(window):
        cov = ret.mul(mkt, axis=0).rolling(window).mean() - ret.rolling(window).mean().mul(
            mkt.rolling(window).mean(), axis=0
        )
        return cov.div(mkt.rolling(window).var(ddof=0), axis=0)

    beta_63 = rolling_beta(63)
    idio_var = ret.rolling(63).var(ddof=0) - beta_63.pow(2).mul(mkt.rolling(63).var(ddof=0), axis=0)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    bb_mid, bb_std = close.rolling(20).mean(), close.rolling(20).std()
    typical = (high + low + close) / 3
    true_range = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()]
    ).groupby(level=0).max()

    return {
        "mom_12_1": close.shift(21) / close.shift(252) - 1,
        "mom_6_1": close.shift(21) / close.shift(126) - 1,
        "mom_3m": close / close.shift(63) - 1,
        "rev_1m": close / close.shift(21) - 1,
        "rev_1w": close / close.shift(5) - 1,
        "high_52w": close / close.rolling(252).max(),
        "trend_200": close / close.rolling(200).mean(),
        "vol_60": ret.rolling(60).std(),
        "vol_252": ret.rolling(252).std(),
        "beta_252": rolling_beta(252),
        "idio_vol_63": np.sqrt(idio_var.clip(lower=0)),
        "max_ret_21": ret.rolling(21).max(),
        "dollar_vol": (close * volume).rolling(21).median(),
        "volume_surge": volume.rolling(5).mean() / volume.rolling(63).mean(),
        "rsi_14": 100 - 100 / (1 + gain / loss.replace(0, np.nan)),
        "bb_percent": (close - (bb_mid - 2 * bb_std)) / (4 * bb_std).replace(0, np.nan),
        "vwap_ratio": close
        / ((typical * volume).rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)),
        "atr_pct": true_range.reindex(close.index).rolling(14).mean() / close,
    }


def row_rank_corr(a, b):
    """Per-row Spearman correlation of two aligned wide frames (NaN-aware)."""
    valid = a.notna() & b.notna()
    ra = a.where(valid).rank(axis=1)
    rb = b.where(valid).rank(axis=1)
    ra = ra.sub(ra.mean(axis=1), axis=0)
    rb = rb.sub(rb.mean(axis=1), axis=0)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    return (num / den).where(valid.sum(axis=1) >= 10)


def evaluate(signal, direction, fwd, dates, h, top_pct, commission):
    """Long-only top-quantile book vs equal-weight universe, rebalanced every h dates."""
    reb = dates[::h]
    s = (signal.loc[reb] * direction).where(fwd.loc[reb].notna())
    r = fwd.loc[reb].where(s.notna())

    ic = row_rank_corr(s, r).dropna()

    # method="first" breaks ties (e.g. many names exactly at their 52-week
    # high) so the top bucket is never empty.
    pct_rank = s.rank(axis=1, pct=True, method="first")
    n_valid = s.notna().sum(axis=1)
    top = pct_rank > 1 - top_pct
    bench = r.mean(axis=1)
    book = r.where(top).mean(axis=1)
    active_gross = book - bench

    weights = top.astype(float).div(top.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = 1.0
    active_net = active_gross - turnover * commission

    ok = (n_valid >= 20) & book.notna()
    active_gross, active_net, bench = active_gross[ok], active_net[ok], bench[ok]
    per_year = 252 / h

    quintile = np.ceil(pct_rank * 5).clip(1, 5)
    q_means = [
        float((r.where(quintile == q).mean(axis=1) - bench).mean() * per_year)
        for q in range(1, 6)
    ]
    diffs = np.diff(q_means)
    monotone = bool((diffs > 0).all() or (diffs < 0).all())

    yearly = active_net.groupby(active_net.index.year).sum()
    beta, intercept = np.polyfit(bench.values, active_net.values, 1)
    alpha_resid = active_net - beta * bench
    book_net = bench + active_net

    def sharpe(x):
        return float(x.mean() / x.std(ddof=1) * np.sqrt(per_year))

    return {
        "ic_mean": float(ic.mean()),
        "ic_t": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))),
        "active_gross_ann": float(active_gross.mean() * per_year),
        "active_net_ann": float(active_net.mean() * per_year),
        "ir_net": sharpe(active_net),
        "turnover_ann": float(turnover[ok].mean() * per_year),
        "active_beta": float(beta),
        "alpha_ann": float(intercept * per_year),
        "alpha_t": float(
            alpha_resid.mean() / (alpha_resid.std(ddof=1) / np.sqrt(len(alpha_resid)))
        ),
        "book_sharpe": sharpe(book_net),
        "bench_sharpe": sharpe(bench),
        "q5_minus_q1_ann": q_means[4] - q_means[0],
        "monotone": monotone,
        "years_positive": f"{int((yearly > 0).sum())}/{len(yearly)}",
    }


def main():
    parser = argparse.ArgumentParser(description="Screen single-signal long-only books")
    parser.add_argument("--universe", default="universes/liquid_top200_2016.txt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--timeframe", default="1Day")
    parser.add_argument(
        "--holdout-start",
        default="2025-05-01",
        help="First date of the untouched hold-out (default 2025-05-01)",
    )
    parser.add_argument("--top-pct", type=float, default=0.2)
    parser.add_argument("--commission", type=float, default=0.001)
    parser.add_argument("--out", default="logs/signal_eda.csv")
    args = parser.parse_args()

    store = DataStore(data_dir=args.data_dir)
    symbols = resolve_universe(args.universe, data_store=store, timeframe=args.timeframe)
    f = load_wide(store, symbols, args.timeframe)
    close = f["close"]
    signals = compute_signals(f)

    holdout = pd.Timestamp(args.holdout_start, tz=close.index.tz)
    all_dates = close.index
    rows = []
    for h in HORIZONS:
        fwd = close.shift(-h) / close - 1
        # A forward window must end before the hold-out starts.
        end_dates = pd.Series(all_dates, index=all_dates).shift(-h)
        usable = all_dates[WARMUP:][(end_dates.iloc[WARMUP:] < holdout).values]
        for name, (direction, desc) in SIGNALS.items():
            res = evaluate(
                signals[name], direction, fwd, usable, h, args.top_pct, args.commission
            )
            rows.append({"signal": name, "horizon": h, **res, "description": desc})

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(
        f"Universe {args.universe}: {close.shape[1]} symbols | in-sample from "
        f"{all_dates[WARMUP].date()}, last forward window ends before (hold-out from "
        f"{holdout.date()} excluded) | long-only top {args.top_pct:.0%} vs equal-weight "
        f"universe, cost {args.commission} per unit turnover\n"
    )
    cols = [
        "signal", "ic_t", "active_gross_ann", "active_net_ann", "ir_net", "active_beta",
        "alpha_ann", "alpha_t", "book_sharpe", "bench_sharpe", "turnover_ann",
        "q5_minus_q1_ann", "monotone", "years_positive",
    ]
    fmt = {
        "ic_t": "{:+.2f}".format,
        "active_gross_ann": "{:+.2%}".format,
        "active_net_ann": "{:+.2%}".format,
        "ir_net": "{:+.2f}".format,
        "active_beta": "{:+.2f}".format,
        "alpha_ann": "{:+.2%}".format,
        "alpha_t": "{:+.2f}".format,
        "book_sharpe": "{:.2f}".format,
        "bench_sharpe": "{:.2f}".format,
        "turnover_ann": "{:.1f}x".format,
        "q5_minus_q1_ann": "{:+.2%}".format,
    }
    for h in HORIZONS:
        block = out[out["horizon"] == h].sort_values("ir_net", ascending=False)
        print(f"=== {h}-day horizon (rebalance every {h} day{'s' if h > 1 else ''}) ===")
        print(block[cols].to_string(index=False, formatters=fmt))
        print()

    # Redundancy: average cross-sectional rank correlation between signals.
    sample = all_dates[WARMUP:][all_dates[WARMUP:] < holdout][::21]
    names = list(SIGNALS)
    corr = pd.DataFrame(index=names, columns=names, dtype=float)
    for i, a in enumerate(names):
        for b in names[i:]:
            sa = signals[a].loc[sample] * SIGNALS[a][0]
            sb = signals[b].loc[sample] * SIGNALS[b][0]
            corr.loc[a, b] = corr.loc[b, a] = row_rank_corr(sa, sb).mean()
    corr.to_csv(Path(args.out).with_name("signal_eda_corr.csv"))
    print("Average cross-sectional rank correlation (signed by direction), saved to "
          f"{Path(args.out).with_name('signal_eda_corr.csv')}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(corr.round(2).to_string())


if __name__ == "__main__":
    main()
