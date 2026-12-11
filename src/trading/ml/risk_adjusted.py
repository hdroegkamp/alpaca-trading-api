"""Risk-adjusted label inputs and per-date feature ranking for the pooled panel.

A raw forward-return label rewards volatility. In a rising market, high-beta
names land among the winners more often than among the losers. Either way,
the top and bottom tails of raw returns are crowded with volatile names. The
helpers here give label variants that volatility alone can't predict:

- ``beta`` and the market's forward return give a *residual* return,
  ``forward_return - beta * market_forward_return``, that doesn't reward a
  stock for amplifying the market.
- ``idio_vol`` scales that residual to return per unit of stock-specific risk.
- ``vol_group`` lets labels be ranked within volatility groups, so every
  group contributes the same share of winners and losers.

Every trailing quantity at date t uses only returns up to and including t.
The market is the equal-weight universe, the same one the backtest
benchmarks against.
"""

from typing import Iterable

import numpy as np
import pandas as pd


def add_risk_columns(
    panel: pd.DataFrame,
    forward_periods: int,
    beta_window: int = 252,
    vol_window: int = 63,
    n_vol_groups: int = 5,
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """Add trailing risk estimates and residual-return label inputs.

    Args:
        panel: ``build_panel`` output (needs ``close`` and ``forward_return``).
        forward_periods: Horizon of ``forward_return``, in bars.
        beta_window: Trailing days for beta to the equal-weight market.
        vol_window: Trailing days for total and idiosyncratic volatility.
        n_vol_groups: Number of per-date trailing-volatility groups.

    Returns:
        Copy of ``panel`` with ``beta``, ``vol`` (daily, total),
        ``idio_vol`` (daily), ``vol_pct`` (per-date percentile of ``vol``),
        ``vol_group`` (0 = calmest), ``market_forward_return`` and
        ``resid_forward_return``. Also ``label_resid_ivol``, the residual
        over ``idio_vol * sqrt(forward_periods)``. These are NaN where
        history is too short.
    """
    closes = panel.pivot(index=date_col, columns=symbol_col, values="close").sort_index()
    rets = closes.pct_change(fill_method=None)
    market = rets.mean(axis=1, skipna=True)

    min_beta = beta_window // 2
    cov = rets.rolling(beta_window, min_periods=min_beta).cov(market)
    beta = cov.div(market.rolling(beta_window, min_periods=min_beta).var(), axis=0)

    min_vol = vol_window // 2
    total_var = rets.rolling(vol_window, min_periods=min_vol).var()
    market_var = market.rolling(vol_window, min_periods=min_vol).var()
    # OLS identity: var(resid) = var(r) - beta^2 var(m). Uses the longer-window beta,
    # so floor it at a sliver of total variance rather than let it go negative.
    idio_var = (total_var - beta.pow(2).mul(market_var, axis=0)).clip(lower=0.05 * total_var)

    def stack(wide: pd.DataFrame, name: str) -> pd.Series:
        return wide.stack(future_stack=True).rename(name)

    risk = pd.concat(
        [stack(beta, "beta"), stack(np.sqrt(total_var), "vol"), stack(np.sqrt(idio_var), "idio_vol")],
        axis=1,
    ).reset_index()

    out = panel.merge(risk, on=[date_col, symbol_col], how="left")
    by_date = out.groupby(date_col)
    out["vol_pct"] = by_date["vol"].rank(pct=True)
    # Equal-size groups: (rank - 1) * k // n puts ranks 1..n into k groups of n/k.
    vol_rank = by_date["vol"].rank(method="first")
    out["vol_group"] = np.floor((vol_rank - 1) * n_vol_groups / by_date["vol"].transform("count"))
    out["market_forward_return"] = by_date["forward_return"].transform("mean")
    out["resid_forward_return"] = out["forward_return"] - out["beta"] * out["market_forward_return"]
    out["label_resid_ivol"] = out["resid_forward_return"] / (
        out["idio_vol"] * np.sqrt(forward_periods)
    )
    return out


def rank_features_by_date(
    panel: pd.DataFrame, feature_cols: Iterable[str], date_col: str = "date"
) -> pd.DataFrame:
    """Replace each feature with its percentile rank within its date (NaN stays NaN)."""
    out = panel.copy()
    cols = list(feature_cols)
    out[cols] = out.groupby(date_col)[cols].rank(pct=True).astype("float32")
    return out
