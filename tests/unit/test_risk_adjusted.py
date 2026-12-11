"""Unit tests for risk-adjusted labels and per-date feature ranking."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.trading.ml.cross_sectional_labels import add_cross_sectional_labels
from src.trading.ml.risk_adjusted import add_risk_columns, rank_features_by_date


def _panel(daily_returns: dict, forward_periods: int = 1) -> pd.DataFrame:
    """Long panel (date, symbol, close, forward_return) from per-symbol daily returns."""
    n = len(next(iter(daily_returns.values())))
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    frames = []
    for sym, r in daily_returns.items():
        close = pd.Series(100 * np.cumprod(1 + np.asarray(r)), index=dates)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": sym,
                    "close": close.values,
                    "forward_return": (close.shift(-forward_periods) / close - 1).values,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestAddRiskColumns:
    def test_beta_to_equal_weight_market(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 0.01, 300)
        # B moves exactly 2x A, so the market is 1.5 A: beta_A = 2/3, beta_B = 4/3.
        out = add_risk_columns(_panel({"A": a, "B": 2 * a}), forward_periods=1, beta_window=100)
        last = out[out["date"] == out["date"].max()].set_index("symbol")
        assert last.loc["A", "beta"] == pytest.approx(2 / 3, rel=1e-6)
        assert last.loc["B", "beta"] == pytest.approx(4 / 3, rel=1e-6)

    def test_residual_return_removes_beta_times_market(self):
        rng = np.random.default_rng(1)
        rets = {s: rng.normal(0, 0.01 * (i + 1), 300) for i, s in enumerate("ABCD")}
        out = add_risk_columns(_panel(rets, forward_periods=5), forward_periods=5, beta_window=100)
        row = out.dropna(subset=["resid_forward_return"]).iloc[-1]
        same_day = out[out["date"] == row["date"]]
        market_fwd = same_day["forward_return"].mean()
        assert row["market_forward_return"] == pytest.approx(market_fwd)
        assert row["resid_forward_return"] == pytest.approx(
            row["forward_return"] - row["beta"] * market_fwd
        )
        assert row["label_resid_ivol"] == pytest.approx(
            row["resid_forward_return"] / (row["idio_vol"] * np.sqrt(5))
        )

    def test_vol_groups_order_by_trailing_volatility(self):
        rng = np.random.default_rng(2)
        rets = {f"S{i}": rng.normal(0, 0.005 * (i + 1), 200) for i in range(10)}
        out = add_risk_columns(_panel(rets), forward_periods=1, vol_window=63, n_vol_groups=5)
        last = out[out["date"] == out["date"].max()].set_index("symbol")
        assert last.loc["S0", "vol_group"] == 0 and last.loc["S9", "vol_group"] == 4
        assert last["vol_group"].value_counts().tolist() == [2] * 5

    def test_trailing_columns_use_no_future_returns(self):
        rng = np.random.default_rng(3)
        rets = {s: rng.normal(0, 0.01, 200) for s in "ABC"}
        base = add_risk_columns(_panel(rets), forward_periods=1, beta_window=60, vol_window=30)
        shocked = {s: r.copy() for s, r in rets.items()}
        shocked["A"][150:] *= 10  # change only the future after day 149
        moved = add_risk_columns(_panel(shocked), forward_periods=1, beta_window=60, vol_window=30)
        cut = base["date"].unique()[149]
        cols = ["beta", "vol", "idio_vol", "vol_pct"]
        pd.testing.assert_frame_equal(
            base.loc[base["date"] <= cut, cols].reset_index(drop=True),
            moved.loc[moved["date"] <= cut, cols].reset_index(drop=True),
        )


class TestGroupedLabels:
    def test_each_group_contributes_equal_winners_and_losers(self):
        panel = pd.DataFrame(
            {
                "date": ["d"] * 20,
                "symbol": [f"S{i}" for i in range(20)],
                # The high-vol group (1) has all the extreme returns.
                "vol_group": [0] * 10 + [1] * 10,
                "ret": list(np.linspace(-0.01, 0.01, 10)) + list(np.linspace(-0.5, 0.5, 10)),
            }
        )
        raw = add_cross_sectional_labels(panel, return_col="ret")
        assert set(raw["vol_group"]) == {1}  # ungrouped: volatility decides every label

        grouped = add_cross_sectional_labels(panel, return_col="ret", group_col="vol_group")
        counts = grouped.groupby(["vol_group", "target"]).size()
        assert counts.tolist() == [2, 2, 2, 2]

    def test_rows_without_a_group_are_not_labeled(self):
        panel = pd.DataFrame(
            {
                "date": ["d"] * 12,
                "symbol": [f"S{i}" for i in range(12)],
                "vol_group": [np.nan] * 2 + [0] * 10,
                "ret": np.linspace(-1, 1, 12),
            }
        )
        out = add_cross_sectional_labels(panel, return_col="ret", group_col="vol_group")
        assert out["vol_group"].notna().all()


def test_rank_features_by_date():
    panel = pd.DataFrame(
        {
            "date": ["a", "a", "a", "b", "b"],
            "f": [10.0, 30.0, 20.0, -1.0, np.nan],
        }
    )
    out = rank_features_by_date(panel, ["f"])
    assert out["f"].tolist()[:4] == pytest.approx([1 / 3, 1.0, 2 / 3, 1.0])
    assert np.isnan(out["f"].iloc[4])
