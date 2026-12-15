"""Unit tests for PerformanceMetrics.alpha_beta (beta-adjusted alpha)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.trading.backtest.metrics import PerformanceMetrics


def _market(n=2000, seed=0, drift=0.0005):
    rng = np.random.default_rng(seed)
    return pd.Series(drift + 0.01 * rng.standard_normal(n))


class TestAlphaBeta:
    def test_recovers_exact_alpha_and_beta(self):
        m = _market(50)
        r = 0.001 + 1.5 * m
        out = PerformanceMetrics.alpha_beta(r, m)
        assert out["beta"] == pytest.approx(1.5)
        assert out["alpha"] == pytest.approx(0.001 * 252)
        # No residual: the t-stat is undefined rather than infinite.
        assert np.isnan(out["alpha_tstat"])

    def test_t_stat_matches_ols_standard_error(self):
        rng = np.random.default_rng(1)
        m = _market(2000, seed=2)
        r = 0.0004 + 0.8 * m + 0.005 * rng.standard_normal(len(m))
        out = PerformanceMetrics.alpha_beta(r, m)

        X = np.column_stack([np.ones(len(m)), m.to_numpy()])
        coef, res, *_ = np.linalg.lstsq(X, r.to_numpy(), rcond=None)
        s2 = res[0] / (len(m) - 2)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
        assert out["beta"] == pytest.approx(coef[1])
        assert out["alpha"] == pytest.approx(coef[0] * 252)
        assert out["alpha_tstat"] == pytest.approx(coef[0] / se)
        assert out["residual_volatility"] == pytest.approx(np.sqrt(s2 * 252))
        assert out["appraisal_ratio"] == pytest.approx(coef[0] / np.sqrt(s2) * np.sqrt(252))

    def test_high_beta_book_in_rising_market_has_ir_but_no_alpha(self):
        # The case that motivated the metric: no selection skill, just beta.
        rng = np.random.default_rng(3)
        m = _market(2500, seed=4, drift=0.0006)
        r = 1.2 * m + 0.004 * rng.standard_normal(len(m))
        ir = PerformanceMetrics.sharpe_ratio(r - m)
        out = PerformanceMetrics.alpha_beta(r, m)
        assert ir > 0.3
        assert abs(out["alpha_tstat"]) < 2
        assert out["beta"] == pytest.approx(1.2, abs=0.05)

    def test_aligns_on_index_and_drops_nan(self):
        m = pd.Series([0.01, -0.02, 0.03, np.nan, 0.01], index=list("abcde"))
        r = pd.Series([0.02, -0.04, 0.06, 0.5], index=list("abcd"))
        out = PerformanceMetrics.alpha_beta(r, m)
        assert out["beta"] == pytest.approx(2.0)
        assert out["alpha"] == pytest.approx(0.0, abs=1e-12)

    def test_too_few_points_or_flat_market_is_nan(self):
        two = PerformanceMetrics.alpha_beta(pd.Series([0.01, 0.02]), pd.Series([0.0, 0.01]))
        flat = PerformanceMetrics.alpha_beta(pd.Series([0.01, 0.02, 0.0]), pd.Series([0.01] * 3))
        for out in (two, flat):
            assert all(np.isnan(v) for v in out.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
