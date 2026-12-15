#!/usr/bin/env python3
"""Judge the pooled cross-sectional *method* across many out-of-sample windows.

A single 60-day holdout is far too short to tell skill from noise (a 60-day
Sharpe has a standard error of ~2). This script answers the prior question —
does the method hold up across many expanding-window walk-forward folds? —
and is the place to compare method changes (universe, label horizon,
rebalance cadence) before anything goes near the promotion gate.

Fold models train on the *labeled* panel (extremes only, as in production)
but are backtested on the *full* panel — every symbol on every date, as the
live rebalance sees it (see src/trading/ml/promotion.py).

The book is long-only (top --top-pct names, equal weight), so every result
is shown next to an equal-weight benchmark of the whole universe. The book's
daily return is regressed on the benchmark's: the intercept (alpha) and its
t-stat measure stock-picking skill, and are what the promotion gate uses
(t > 2). The information ratio (IR, Sharpe of book minus benchmark) is still
shown, but it credits a book for simply holding higher-beta stocks in a
rising market. A long-only book's own Sharpe is mostly the market's.

Everything on or after --holdout-start is excluded, including the last
--forward-periods dates before it (their labels would reach into it), so
method comparisons here never touch the untouched hold-out.

Reports:
  - per-fold net alpha, alpha t-stat, beta, IR, Sharpe, benchmark Sharpe,
    return, max drawdown
  - stitched out-of-sample alpha t-stat, alpha, beta, IR and Sharpe, net of
    --commission and of --alt-commission
  - rank IC (Spearman of score vs the label-horizon forward return), with a
    t-stat over non-overlapping dates
  - the same IC for simple raw-feature baselines (does the model add anything?)
  - a random-score null for the stitched alpha t-stat and IR (same cadence
    and costs)
  - how often a rolling --window-day Sharpe clears 0 (how noisy a short gate is)

Usage:
    python scripts/evaluate_walk_forward.py --universe starter
    python scripts/evaluate_walk_forward.py --universe universes/top30.txt
    python scripts/evaluate_walk_forward.py --universe starter --forward-periods 5 --rebalance-every 5
    python scripts/evaluate_walk_forward.py --universe universes/liquid_top200_2016.txt \
        --forward-periods 21 --rebalance-every 21 --label resid_volgroup --rank-features

Label variants (--label), see src/trading/ml/risk_adjusted.py:
  raw             rank the raw forward return (the production label)
  resid_ivol      rank (forward return - beta x market forward return) / idiosyncratic vol
  resid_volgroup  rank forward return - beta x market forward return within each
                  trailing-volatility group, so volatility can't predict the label
Every run also reports how volatility-neutral the scores and picks are.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.trading.backtest.portfolio import PortfolioBacktest
from src.trading.data.quality import audit_symbols, summarize_audit
from src.trading.data.storage import DataStore
from src.trading.data.universe import resolve_universe
from src.trading.ml.cross_sectional_labels import add_cross_sectional_labels
from src.trading.ml.feature_engineering import FeatureEngineering
from src.trading.ml.panel import build_panel
from src.trading.ml.promotion import walk_forward_backtest
from src.trading.ml.risk_adjusted import add_risk_columns, rank_features_by_date

LABELS = {
    "raw": {"return_col": "forward_return"},
    "resid_ivol": {"return_col": "label_resid_ivol"},
    "resid_volgroup": {"return_col": "resid_forward_return", "group_col": "vol_group"},
}


class _RandomScorer:
    """Stand-in fold model that scores every row uniformly at random."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def predict_proba(self, X):
        p = self.rng.random(len(X))
        return np.column_stack([1 - p, p])


def _backtest(panel, folds, feature_cols, args, commission):
    bt = PortfolioBacktest(
        panel=panel,
        fold_models=folds,
        feature_columns=feature_cols,
        top_pct=args.top_pct,
        commission=commission,
        rebalance_every_n_days=args.rebalance_every,
    )
    results = bt.run()
    return results, bt.get_summary()


def _rank_ic(scored, score_col, step):
    """Per-date Spearman IC of ``score_col`` vs forward_return, on every ``step``-th date.

    With an h-day label, consecutive dates' forward returns overlap, so only
    every h-th date is used — otherwise the t-stat is inflated ~sqrt(h).
    """
    dates = np.sort(scored["date"].unique())[::step]
    valid = scored[scored["date"].isin(dates)].dropna(subset=[score_col, "forward_return"])
    ic = valid.groupby("date").apply(
        lambda g: g[score_col].rank().corr(g["forward_return"].rank()) if len(g) >= 3 else np.nan,
        include_groups=False,
    ).dropna()
    t_stat = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
    return ic, t_stat


def main():
    parser = argparse.ArgumentParser(description="Walk-forward evaluation of the pooled method")
    parser.add_argument("--universe", default="starter")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--timeframe", default="1Day")
    parser.add_argument(
        "--holdout-start",
        default="2025-05-01",
        help="First date of the untouched hold-out, excluded here (default 2025-05-01)",
    )
    parser.add_argument("--min-history", type=int, default=70)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument(
        "--forward-periods",
        type=int,
        default=1,
        help="Label horizon in bars (default 1). The embargo is set to match.",
    )
    parser.add_argument(
        "--rebalance-every", type=int, default=1, help="Rebalance cadence in trading days"
    )
    parser.add_argument(
        "--top-pct",
        type=float,
        default=0.2,
        help="Long-only book size, and the fraction of each date labeled 1",
    )
    parser.add_argument(
        "--bottom-pct",
        type=float,
        default=0.2,
        help="Fraction of each date labeled 0 (training labels only; no shorts)",
    )
    parser.add_argument(
        "--label", choices=sorted(LABELS), default="raw", help="Label variant (default raw)"
    )
    parser.add_argument(
        "--rank-features",
        action="store_true",
        help="Percentile-rank every feature within its date before training and scoring",
    )
    parser.add_argument("--beta-window", type=int, default=252)
    parser.add_argument("--vol-window", type=int, default=63)
    parser.add_argument("--vol-groups", type=int, default=5)
    parser.add_argument("--commission", type=float, default=0.001)
    parser.add_argument(
        "--alt-commission",
        type=float,
        default=0.0002,
        help="Second cost level to report the stitched Sharpe at (default 0.0002)",
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=30)
    parser.add_argument("--n-null", type=int, default=50, help="Random-score null trials")
    parser.add_argument("--window", type=int, default=60, help="Rolling Sharpe window (days)")
    args = parser.parse_args()

    store = DataStore(data_dir=args.data_dir)
    symbols = resolve_universe(args.universe, data_store=store, timeframe=args.timeframe)
    for line in summarize_audit(audit_symbols(store, symbols, args.timeframe)):
        print(f"WARNING: {line}")
    panel = build_panel(
        symbols,
        store,
        timeframe=args.timeframe,
        forward_periods=args.forward_periods,
        min_history=args.min_history,
    )
    # Drop the hold-out, and the last forward_periods dates before it, whose
    # forward returns were computed from hold-out closes.
    holdout = pd.Timestamp(args.holdout_start, tz=panel["date"].dt.tz)
    pre_dates = np.sort(panel.loc[panel["date"] < holdout, "date"].unique())
    keep = pre_dates[: len(pre_dates) - args.forward_periods]
    panel = panel[panel["date"].isin(keep)].reset_index(drop=True)
    feature_cols = FeatureEngineering.FEATURE_COLUMNS
    panel = add_risk_columns(
        panel,
        forward_periods=args.forward_periods,
        beta_window=args.beta_window,
        vol_window=args.vol_window,
        n_vol_groups=args.vol_groups,
    )
    if args.rank_features:
        panel = rank_features_by_date(panel, feature_cols)
    labeled = add_cross_sectional_labels(
        panel, top_quantile=args.top_pct, bottom_quantile=args.bottom_pct, **LABELS[args.label]
    )
    print(
        f"Universe '{args.universe}': {panel['symbol'].nunique()} symbols, "
        f"{panel['date'].nunique()} dates, {panel['date'].min().date()} -> "
        f"{panel['date'].max().date()} (hold-out from {holdout.date()} excluded) | "
        f"label horizon {args.forward_periods}d, "
        f"rebalance every {args.rebalance_every}d"
    )
    print(
        f"Label '{args.label}', features {'ranked per date' if args.rank_features else 'raw'} | "
        f"{len(labeled):,} labeled rows, {labeled['date'].nunique()} labeled dates"
    )

    wf = walk_forward_backtest(
        labeled,
        panel,
        feature_cols=feature_cols,
        model_params={
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
        },
        n_splits=args.n_splits,
        embargo_periods=args.forward_periods,
        top_pct=args.top_pct,
        commission=args.commission,
        rebalance_every_n_days=args.rebalance_every,
    )
    folds = wf["folds"]

    # --- Per-fold portfolio performance ---------------------------------
    print(f"\nPer-fold out-of-sample results (long-only, commission={args.commission}):")
    print(f"{'fold':>4}  {'test window':<25} {'days':>5} {'alpha':>7} {'alpha t':>7} "
          f"{'beta':>5} {'net IR':>7} {'net SR':>7} {'bench SR':>8} {'net ret':>8} "
          f"{'bench ret':>9} {'max DD':>8}")
    n_alpha_pos = n_ir_pos = 0
    for f in folds:
        _, net = _backtest(panel, [f], feature_cols, args, args.commission)
        n_alpha_pos += net["alpha"] > 0
        n_ir_pos += net["information_ratio"] > 0
        td = f["test_dates"]
        window = f"{td.min().date()} -> {td.max().date()}"
        print(f"{f['fold']:>4}  {window:<25} {len(td):>5} {net['alpha']:>7.1%} "
              f"{net['alpha_tstat']:>7.2f} {net['beta']:>5.2f} {net['information_ratio']:>7.2f} "
              f"{net['sharpe_ratio']:>7.2f} {net['benchmark_sharpe']:>8.2f} "
              f"{net['total_return']:>8.1%} {net['benchmark_total_return']:>9.1%} "
              f"{net['max_drawdown']:>8.1%}")
    print(f"Folds with positive net alpha: {n_alpha_pos}/{len(folds)} "
          f"(positive net IR, not beta-adjusted: {n_ir_pos}/{len(folds)})")

    # --- Stitched OOS curve ---------------------------------------------
    net_results, net_summary = wf["results"], wf["summary"]
    _, alt_summary = _backtest(panel, folds, feature_cols, args, args.alt_commission)
    _, gross_summary = _backtest(panel, folds, feature_cols, args, 0.0)
    n_days = len(net_results)
    print(f"\nStitched OOS ({n_days} days), book regressed on the equal-weight benchmark:")
    print(f"  alpha t-stat net@{args.commission} {net_summary['alpha_tstat']:+.2f} "
          f"(gate bar > 2.0), net@{args.alt_commission} {alt_summary['alpha_tstat']:+.2f}, "
          f"gross {gross_summary['alpha_tstat']:+.2f}")
    print(f"  alpha net@{args.commission} {net_summary['alpha']:+.2%}/yr, beta "
          f"{net_summary['beta']:.2f}, residual vol {net_summary['residual_volatility']:.1%}, "
          f"appraisal ratio {net_summary['appraisal_ratio']:+.2f}")
    print(f"  IR (not beta-adjusted) net@{args.commission} "
          f"{net_summary['information_ratio']:.2f}, net@{args.alt_commission} "
          f"{alt_summary['information_ratio']:.2f}, gross {gross_summary['information_ratio']:.2f}")
    print(f"  Sharpe net@{args.commission} {net_summary['sharpe_ratio']:.2f} vs equal-weight "
          f"benchmark {net_summary['benchmark_sharpe']:.2f} | total return "
          f"{net_summary['total_return']:.1%} vs {net_summary['benchmark_total_return']:.1%}, "
          f"max DD {net_summary['max_drawdown']:.1%}")
    print(f"  (IR/Sharpe standard error at this length ~ {np.sqrt(252 / n_days):.2f})")

    # --- Rank IC: model vs raw-feature baselines --------------------------
    scored_parts = []
    for f in folds:
        rows = panel[panel["date"].isin(f["test_dates"])].dropna(subset=feature_cols).copy()
        X = f["scaler"].transform(rows[feature_cols].values)
        rows["score"] = f["model"].predict_proba(X)[:, 1]
        scored_parts.append(rows)
    scored = pd.concat(scored_parts, ignore_index=True)

    print(f"\nRank IC vs {args.forward_periods}-day forward return "
          f"(non-overlapping OOS dates):")
    ic, t = _rank_ic(scored, "score", args.forward_periods)
    print(f"  {'model':<18} mean IC {ic.mean():+.4f}  t-stat {t:+.2f}  "
          f"(% dates > 0: {(ic > 0).mean():.0%}, n={len(ic)})")
    for feat in ["momentum_5d", "momentum_20d", "rsi", "volatility_20d"]:
        fic, ft = _rank_ic(scored, feat, args.forward_periods)
        print(f"  {feat:<18} mean IC {fic.mean():+.4f}  t-stat {ft:+.2f}")

    resid_ic, resid_t = _rank_ic(
        scored.drop(columns="forward_return").rename(columns={"resid_forward_return": "forward_return"}),
        "score",
        args.forward_periods,
    )
    print(f"  {'model vs residual':<18} mean IC {resid_ic.mean():+.4f}  t-stat {resid_t:+.2f}"
          "  (forward return - beta x market)")

    # --- Volatility neutrality --------------------------------------------
    step_dates = np.sort(scored["date"].unique())[:: args.rebalance_every]
    at_rebal = scored[scored["date"].isin(step_dates)].dropna(subset=["vol_pct"])
    vol_corr = at_rebal.groupby("date").apply(
        lambda g: g["score"].rank().corr(g["vol"].rank()), include_groups=False
    )
    picks = at_rebal.groupby("date", group_keys=False).apply(
        lambda g: g.nlargest(max(1, round(len(g) * args.top_pct)), "score"), include_groups=False
    )
    print(f"\nVolatility neutrality (on {len(step_dates)} rebalance dates):")
    print(f"  mean per-date Spearman(score, trailing vol) {vol_corr.mean():+.3f}")
    print(f"  picks' mean trailing-vol percentile {picks['vol_pct'].mean():.0%} "
          f"(universe 50%); share in top vol quintile {(picks['vol_pct'] > 0.8).mean():.0%} "
          f"(neutral 20%); mean beta {picks['beta'].mean():.2f} vs universe "
          f"{at_rebal['beta'].mean():.2f}")

    # --- Random-score null ----------------------------------------------
    if args.n_null > 0:
        null_t, null_ir = [], []
        for seed in range(args.n_null):
            rand_folds = [{**f, "model": _RandomScorer(seed * 1000 + f["fold"])} for f in folds]
            _, s = _backtest(panel, rand_folds, feature_cols, args, args.commission)
            null_t.append(s["alpha_tstat"])
            null_ir.append(s["information_ratio"])
        null_t, null_ir = np.array(null_t), np.array(null_ir)
        print(f"\nRandom-score null ({args.n_null} trials, same cadence/costs; random books "
              "churn more, so compare gross too):")
        print(f"  alpha t-stat: mean {null_t.mean():+.2f}, 5th-95th pct "
              f"[{np.percentile(null_t, 5):+.2f}, {np.percentile(null_t, 95):+.2f}] — model beats "
              f"{(null_t < net_summary['alpha_tstat']).mean():.0%} of random books")
        print(f"  IR:           mean {null_ir.mean():+.2f}, 5th-95th pct "
              f"[{np.percentile(null_ir, 5):+.2f}, {np.percentile(null_ir, 95):+.2f}] — model beats "
              f"{(null_ir < net_summary['information_ratio']).mean():.0%} of random books")

    # --- How noisy is a short gate? --------------------------------------
    r = net_results["active_return"]
    rolling = (r.rolling(args.window).mean() / r.rolling(args.window).std() * np.sqrt(252)).dropna()
    print(f"\nRolling {args.window}-day net IR over the OOS curve: "
          f"> 0 in {(rolling > 0).mean():.0%} of windows, "
          f"range [{rolling.min():.2f}, {rolling.max():.2f}], latest {rolling.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()
