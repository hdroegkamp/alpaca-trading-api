"""Score a live paper run against its equal-weight universe benchmark.

Pure functions only: ``scripts/evaluate_paper_run.py`` fetches the account
history, fills and bars, and passes them in here.

The book's daily return comes from the account's closing equity, so it is
net of real fill prices. The book is only partly invested (``--capital-fraction``
plus whole-share rounding), and uninvested cash earns nothing on paper. It is
therefore compared with a *matched* benchmark: the equal-weight universe
return scaled by the fraction invested at the previous close,
``w[t-1] * ew[t]``. The excess over that, and its Sharpe (the information
ratio, IR), still credit the picks for holding higher-beta stocks than the
universe: in a rising market that alone beats the benchmark. So the headline
number is the beta-adjusted alpha: regress the book's daily return on the
universe's, ``book = a + beta * ew + e``. The fitted beta absorbs both the
fraction invested and the picks' own beta; the intercept ``a`` (annualized
as ``alpha``) and its t-stat are what the research gates use.
"""

from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from ..backtest.metrics import PerformanceMetrics

TRADING_DAYS = 252


def holdings_from_fills(fills: pd.DataFrame, dates: pd.Index) -> pd.DataFrame:
    """Shares held at each date's close, rebuilt from fills.

    Args:
        fills: One row per filled order, with ``date`` (session date,
            tz-naive), ``symbol`` and ``signed_qty`` (+ buy, - sell).
        dates: Dates to report, tz-naive and normalized.

    Returns:
        DataFrame indexed by ``dates``, one column per symbol ever filled,
        holding the cumulative share count at that date's close. Fills
        dated before the first requested date are carried in.
    """
    if fills.empty:
        return pd.DataFrame(index=dates, dtype=float)
    per_day = fills.groupby(["date", "symbol"])["signed_qty"].sum().unstack(fill_value=0.0)
    all_dates = per_day.index.union(dates)
    held = per_day.reindex(all_dates, fill_value=0.0).cumsum()
    return held.reindex(dates)


def evaluate_paper_run(
    equity: pd.Series,
    closes: pd.DataFrame,
    shares: pd.DataFrame,
    universe: Iterable[str],
    start: pd.Timestamp,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Daily book vs matched-benchmark returns, and a summary.

    Args:
        equity: Account closing equity by session date (tz-naive).
        closes: Daily closes, dates x symbols. Must cover the universe and
            every symbol held.
        shares: Shares held at each close (``holdings_from_fills`` output).
        universe: The benchmark's symbols (equal-weighted each day over
            those with a close on both days).
        start: Date of the first rebalance. Returns start the session after
            it, the first day the book was held from open to close.

    Returns:
        ``(daily, summary)``. ``daily`` has one row per evaluated session
        with ``book``, ``ew``, ``invested`` (previous close), ``matched``
        and ``excess``. ``summary`` adds the regression of ``book`` on
        ``ew`` (``alpha``, ``beta``, ``alpha_tstat``, ``residual_volatility``,
        ``appraisal_ratio``). It is empty-safe: with no evaluated sessions it
        holds ``n_days = 0`` and nothing else.
    """
    dates = equity.index.intersection(closes.index).sort_values()
    dates = dates[dates >= start]
    equity = equity.loc[dates].astype(float)
    closes = closes.loc[dates].ffill()

    members = [s for s in universe if s in closes.columns]
    ew = closes[members].pct_change(fill_method=None).mean(axis=1, skipna=True)

    held = shares.reindex(index=dates, columns=closes.columns, fill_value=0.0).fillna(0.0)
    long_value = (held * closes.fillna(0.0)).sum(axis=1)
    invested = (long_value / equity).shift(1)

    daily = pd.DataFrame(
        {
            "equity": equity,
            "book": equity.pct_change(),
            "ew": ew,
            "invested": invested,
        }
    )
    daily["matched"] = daily["invested"] * daily["ew"]
    daily["excess"] = daily["book"] - daily["matched"]
    daily = daily.loc[daily.index > start].dropna(subset=["book", "ew", "invested"])

    n = len(daily)
    summary: Dict[str, Any] = {"n_days": n}
    if n == 0:
        return daily, summary

    def total(r: pd.Series) -> float:
        return float((1 + r).prod() - 1)

    curve = equity.loc[: daily.index[-1]]
    summary.update(
        {
            "first_date": daily.index[0].date(),
            "last_date": daily.index[-1].date(),
            "book_return": total(daily["book"]),
            "matched_return": total(daily["matched"]),
            "ew_return": total(daily["ew"]),
            "excess_return": total(daily["book"]) - total(daily["matched"]),
            "avg_invested": float(daily["invested"].mean()),
            "max_drawdown": float((curve / curve.cummax() - 1).min()),
        }
    )
    if n >= 2:
        sd = float(daily["excess"].std(ddof=1))
        summary["tracking_error"] = sd * np.sqrt(TRADING_DAYS)
        summary["information_ratio"] = (
            float(daily["excess"].mean()) / sd * np.sqrt(TRADING_DAYS) if sd > 0 else float("nan")
        )
        # SE of an annualized Sharpe-type ratio is about 1/sqrt(years).
        summary["ir_standard_error"] = float(np.sqrt(TRADING_DAYS / n))
    # Book on universe: alpha, beta, alpha_tstat, residual_volatility,
    # appraisal_ratio (all NaN below 3 sessions).
    summary.update(PerformanceMetrics.alpha_beta(daily["book"], daily["ew"], TRADING_DAYS))
    return daily, summary
