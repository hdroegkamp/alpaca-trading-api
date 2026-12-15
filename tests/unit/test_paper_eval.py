"""Unit tests for the paper-run evaluation (pure functions, no network)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.trading.execution.paper_eval import evaluate_paper_run, holdings_from_fills

D = pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"])


def _fills(rows):
    return pd.DataFrame(rows, columns=["date", "symbol", "signed_qty"]).assign(
        date=lambda f: pd.to_datetime(f["date"])
    )


class TestHoldingsFromFills:
    def test_cumulates_buys_and_sells_by_date(self):
        fills = _fills(
            [
                ("2026-12-07", "AAA", 10),
                ("2026-12-07", "BBB", 5),
                ("2026-12-09", "AAA", -4),
            ]
        )
        held = holdings_from_fills(fills, D)
        assert held["AAA"].tolist() == [10, 10, 6, 6]
        assert held["BBB"].tolist() == [5, 5, 5, 5]

    def test_carries_in_fills_dated_before_the_window(self):
        fills = _fills([("2026-12-01", "AAA", 3)])
        assert holdings_from_fills(fills, D)["AAA"].tolist() == [3, 3, 3, 3]

    def test_no_fills(self):
        held = holdings_from_fills(_fills([]), D)
        assert held.empty and list(held.index) == list(D)


class TestEvaluatePaperRun:
    def _setup(self):
        # Universe AAA, BBB; book holds 10 AAA bought on day 0.
        closes = pd.DataFrame(
            {"AAA": [100.0, 110.0, 99.0, 99.0], "BBB": [50.0, 50.0, 55.0, 55.0]}, index=D
        )
        cash = 1000.0
        equity = cash + 10 * closes["AAA"]  # 2000, 2100, 1990, 1990
        shares = holdings_from_fills(_fills([("2026-12-07", "AAA", 10)]), D)
        return equity, closes, shares

    def test_matched_benchmark_scales_ew_by_prior_invested_fraction(self):
        equity, closes, shares = self._setup()
        daily, s = evaluate_paper_run(equity, closes, shares, ["AAA", "BBB"], D[0])

        assert list(daily.index) == list(D[1:])  # day 0 (the rebalance) is excluded
        # Day 1: book +5%; EW (+10% + 0%)/2 = +5%; invested at day-0 close = 1000/2000.
        assert daily["book"].iloc[0] == pytest.approx(0.05)
        assert daily["ew"].iloc[0] == pytest.approx(0.05)
        assert daily["invested"].iloc[0] == pytest.approx(0.5)
        assert daily["matched"].iloc[0] == pytest.approx(0.025)
        assert daily["excess"].iloc[0] == pytest.approx(0.025)
        # Day 2: invested 1100/2100, EW (-10% + 10%)/2 = 0.
        assert daily["invested"].iloc[1] == pytest.approx(1100 / 2100)
        assert daily["matched"].iloc[1] == pytest.approx(0.0)

        assert s["n_days"] == 3
        assert s["book_return"] == pytest.approx(1990 / 2000 - 1)
        assert s["max_drawdown"] == pytest.approx(1990 / 2100 - 1)
        assert s["ir_standard_error"] == pytest.approx(np.sqrt(252 / 3))
        assert np.isfinite(s["information_ratio"])

    def test_book_tracking_the_matched_benchmark_has_zero_excess(self):
        # Hold the whole equal-weight universe with half the equity.
        closes = pd.DataFrame(
            {"AAA": [100.0, 110.0, 121.0, 110.0], "BBB": [100.0, 90.0, 99.0, 99.0]}, index=D
        )
        # Rebalance to equal weight each close so the book is exactly 50% EW.
        equity = [1000.0]
        for t in range(1, len(D)):
            ew = closes.iloc[t].div(closes.iloc[t - 1]).sub(1).mean()
            equity.append(equity[-1] * (1 + 0.5 * ew))
        equity = pd.Series(equity, index=D)
        held = pd.DataFrame(
            {s: 0.25 * equity / closes[s] for s in ["AAA", "BBB"]}, index=D
        )
        daily, s = evaluate_paper_run(equity, closes, held, ["AAA", "BBB"], D[0])
        assert daily["excess"].abs().max() < 1e-12
        # The regression sees the half-invested book as beta 0.5, no alpha.
        assert s["beta"] == pytest.approx(0.5)
        assert s["alpha"] == pytest.approx(0.0, abs=1e-9)

    def test_ignores_dates_before_start_and_missing_benchmark_names(self):
        equity, closes, shares = self._setup()
        daily, s = evaluate_paper_run(equity, closes, shares, ["AAA", "BBB", "ZZZ"], D[1])
        assert list(daily.index) == list(D[2:])
        assert s["n_days"] == 2

    def test_no_sessions_yet(self):
        equity, closes, shares = self._setup()
        daily, s = evaluate_paper_run(equity.iloc[:1], closes, shares, ["AAA"], D[0])
        assert daily.empty and s == {"n_days": 0}
