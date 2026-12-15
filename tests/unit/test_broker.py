"""Unit tests for the Alpaca broker execution wrapper (no live network calls).

``AlpacaBroker`` accepts an injected ``client``, so every test here runs
against a ``MagicMock`` standing in for ``alpaca.trading.client.TradingClient``
— nothing here touches the network or requires credentials.
"""

import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alpaca.trading.enums import PositionSide

from src.trading.execution.broker import AlpacaBroker
from src.trading.risk.rules import RiskManager


def _position(symbol, qty, side=PositionSide.LONG):
    return SimpleNamespace(symbol=symbol, qty=str(qty), side=side)


def _make_broker(equity=100_000.0, cash=50_000.0, positions=None, is_open=True):
    client = MagicMock()
    client.get_account.return_value = SimpleNamespace(equity=str(equity), cash=str(cash))
    client.get_all_positions.return_value = positions or []
    client.get_clock.return_value = SimpleNamespace(is_open=is_open)
    client.submit_order.return_value = SimpleNamespace(id="order-123")
    return AlpacaBroker(client=client), client


class TestAccountState:
    def test_get_equity_and_cash(self):
        broker, _ = _make_broker(equity=123456.78, cash=999.0)
        assert broker.get_equity() == pytest.approx(123456.78)
        assert broker.get_cash() == pytest.approx(999.0)

    def test_get_positions_derives_sign_from_side(self):
        broker, _ = _make_broker(
            positions=[
                _position("AAPL", 10, PositionSide.LONG),
                _position("TSLA", 5, PositionSide.SHORT),
            ]
        )
        assert broker.get_positions() == {"AAPL": 10.0, "TSLA": -5.0}

    def test_is_market_open(self):
        broker, _ = _make_broker(is_open=False)
        assert broker.is_market_open() is False


class TestCountSessionsBetween:
    def test_counts_sessions_strictly_between(self):
        broker, client = _make_broker()
        # Fri 2026-12-04 signal, today Wed 2026-12-09: Mon 7 and Tue 8 closed since.
        client.get_calendar.return_value = [
            SimpleNamespace(date=date(2026, 12, 7)),
            SimpleNamespace(date=datetime(2026, 12, 8)),
        ]
        assert broker.count_sessions_between(date(2026, 12, 4), date(2026, 12, 9)) == 2
        request = client.get_calendar.call_args.args[0]
        assert request.start == date(2026, 12, 5)
        assert request.end == date(2026, 12, 8)

    def test_ignores_sessions_outside_the_open_interval(self):
        broker, client = _make_broker()
        client.get_calendar.return_value = [
            SimpleNamespace(date=date(2026, 12, 4)),
            SimpleNamespace(date=date(2026, 12, 7)),
            SimpleNamespace(date=date(2026, 12, 9)),
        ]
        assert broker.count_sessions_between(date(2026, 12, 4), date(2026, 12, 9)) == 1

    def test_adjacent_days_need_no_api_call(self):
        broker, client = _make_broker()
        assert broker.count_sessions_between(date(2026, 12, 7), date(2026, 12, 8)) == 0
        client.get_calendar.assert_not_called()


class TestSubmitTargetWeights:
    def test_dry_run_computes_but_does_not_submit(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.2},
            prices={"AAPL": 100.0},
            dry_run=True,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "dry_run"
        assert row["side"] == "buy"
        assert row["qty"] == 200  # 0.2 * 100_000 / 100
        client.submit_order.assert_not_called()

    def test_live_submits_market_order(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.2},
            prices={"AAPL": 100.0},
            dry_run=False,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "submitted"
        client.submit_order.assert_called_once()
        submitted_request = client.submit_order.call_args[0][0]
        assert submitted_request.symbol == "AAPL"
        assert submitted_request.qty == 200

    def test_symbol_dropped_from_book_is_closed_out(self):
        broker, client = _make_broker(
            equity=100_000.0, positions=[_position("TSLA", 50, PositionSide.LONG)]
        )

        results = broker.submit_target_weights(
            target_weights={},  # TSLA no longer in the book
            prices={"TSLA": 200.0},
            dry_run=False,
        )

        row = next(r for r in results if r["symbol"] == "TSLA")
        assert row["side"] == "sell"
        assert row["qty"] == 50
        assert row["status"] == "submitted"

    def test_small_dollar_delta_below_threshold_is_skipped(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.00006},  # $6 target at $5/share -> 1 share, $5 delta
            prices={"AAPL": 5.0},
            dry_run=False,
            min_trade_dollars=50.0,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "no_change"
        client.submit_order.assert_not_called()

    def test_risk_manager_rejection_is_skipped_not_raised(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])
        risk_manager = RiskManager(max_position_size=0.1)  # 10% cap

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.5},  # way over the 10% cap
            prices={"AAPL": 100.0},
            dry_run=False,
            risk_manager=risk_manager,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "rejected_by_risk_manager"
        client.submit_order.assert_not_called()

    def test_missing_price_is_skipped(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.2},
            prices={},
            dry_run=False,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "skipped"
        client.submit_order.assert_not_called()

    def test_short_target_is_rejected_by_default(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"TSLA": -0.2},
            prices={"TSLA": 200.0},
            dry_run=False,
        )

        row = next(r for r in results if r["symbol"] == "TSLA")
        assert row["status"] == "rejected_short_not_allowed"
        client.submit_order.assert_not_called()

    def test_short_target_sells_when_shorting_allowed(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        results = broker.submit_target_weights(
            target_weights={"TSLA": -0.2},
            prices={"TSLA": 200.0},
            dry_run=False,
            allow_short=True,
        )

        row = next(r for r in results if r["symbol"] == "TSLA")
        assert row["side"] == "sell"
        assert row["qty"] == 100  # 0.2 * 100_000 / 200

    def test_existing_short_is_covered_when_shorting_disabled(self):
        broker, client = _make_broker(
            equity=100_000.0, positions=[_position("TSLA", 30, PositionSide.SHORT)]
        )

        results = broker.submit_target_weights(
            target_weights={}, prices={"TSLA": 200.0}, dry_run=False
        )

        row = next(r for r in results if r["symbol"] == "TSLA")
        assert row["side"] == "buy"
        assert row["qty"] == 30
        assert row["status"] == "submitted"


class TestSubmitOrderErrors:
    def test_submit_order_exception_is_recorded_not_raised(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])
        client.submit_order.side_effect = Exception("rejected by exchange")

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.2},
            prices={"AAPL": 100.0},
            dry_run=False,
        )

        row = next(r for r in results if r["symbol"] == "AAPL")
        assert row["status"] == "error"
        assert "rejected by exchange" in row["detail"]

    def test_one_symbol_erroring_does_not_abort_the_rebalance(self):
        broker, client = _make_broker(equity=100_000.0, positions=[])

        good_order = SimpleNamespace(id="order-123")

        def submit_order_side_effect(request):
            if request.symbol == "AAPL":
                raise Exception("rejected by exchange")
            return good_order

        client.submit_order.side_effect = submit_order_side_effect

        results = broker.submit_target_weights(
            target_weights={"AAPL": 0.2, "MSFT": 0.2},
            prices={"AAPL": 100.0, "MSFT": 100.0},
            dry_run=False,
        )

        aapl_row = next(r for r in results if r["symbol"] == "AAPL")
        msft_row = next(r for r in results if r["symbol"] == "MSFT")
        assert aapl_row["status"] == "error"
        assert msft_row["status"] == "submitted"
        assert client.submit_order.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
