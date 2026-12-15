#!/usr/bin/env python3
"""Score the live paper run against its equal-weight universe benchmark.

Read-only: it reads the Alpaca account's daily equity and fills, and fetches
daily bars for the universe. It submits nothing and writes only
data/live/paper_run_eval.csv (one row per evaluated session).

Method, in src/trading/execution/paper_eval.py: book return from closing
equity; benchmark = equal-weight universe return x fraction invested at the
previous close; excess = book - benchmark; IR = annualized Sharpe of the
excess. The headline is the beta-adjusted alpha: the intercept of the book's
daily return regressed on the universe's, with its t-stat, so a book that
just holds high-beta stocks in a rising market isn't credited with skill.
The run starts at the first LIVE rebalance in equity_log.csv, and returns
start the session after it.

Expect the alpha t-stat to stay inside +/-2 for a long time: a few months can
only flag an operational fault or a badly broken model, not confirm an edge.

Usage:
    python scripts/evaluate_paper_run.py
    python scripts/evaluate_paper_run.py --universe universes/liquid_top200_2016.txt --start 2026-12-07
"""

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

import numpy as np
import pandas as pd
from alpaca.common.enums import Sort
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest, GetPortfolioHistoryRequest

from src.trading.data.ingest import AlpacaDataFetcher
from src.trading.data.universe import resolve_universe
from src.trading.execution.paper_eval import evaluate_paper_run, holdings_from_fills

NY = "America/New_York"
EQUITY_LOG = Path("data/live/equity_log.csv")
OUTPUT = Path("data/live/paper_run_eval.csv")

# The deployed configuration (pooled RF, raw 21d label, 21d rebalance,
# liquid_top200_2016) in evaluate_walk_forward.py, pre-hold-out, net of costs.
# See docs/research_log.md (2026-12-14).
RESEARCH_BETA = 1.23
RESEARCH_ALPHA_T = 0.14
# Below this, a daily regression's t-stat is too fragile to quote without a warning.
MIN_SESSIONS_FOR_T = 60


def session_dates(timestamps) -> pd.DatetimeIndex:
    """Exchange-local session dates, tz-naive, from tz-aware timestamps."""
    return pd.DatetimeIndex(timestamps).tz_convert(NY).normalize().tz_localize(None)


def first_live_rebalance() -> pd.Timestamp:
    log = pd.read_csv(EQUITY_LOG)
    if "action" not in log.columns:
        raise SystemExit(f"{EQUITY_LOG} has no 'action' column; pass --start.")
    done = log[(log["mode"] == "LIVE") & (log["action"] == "rebalance")]
    if done.empty:
        raise SystemExit(f"No LIVE rebalance in {EQUITY_LOG}; pass --start.")
    return pd.Timestamp(done["timestamp"].iloc[0]).normalize()


def fetch_equity(client: TradingClient, start: pd.Timestamp) -> pd.Series:
    history = client.get_portfolio_history(
        GetPortfolioHistoryRequest(timeframe="1D", start=start.to_pydatetime())
    )
    stamps = pd.to_datetime(history.timestamp, unit="s", utc=True)
    return pd.Series(history.equity, index=session_dates(stamps), dtype=float)


def fetch_fills(client: TradingClient, start: pd.Timestamp) -> pd.DataFrame:
    rows, after = [], start.tz_localize(NY).tz_convert("UTC").to_pydatetime()
    while True:
        page = client.get_orders(
            GetOrdersRequest(
                status=QueryOrderStatus.CLOSED, after=after, limit=500, direction=Sort.ASC
            )
        )
        for o in page:
            qty = float(o.filled_qty or 0)
            if qty > 0 and o.filled_at is not None:
                sign = 1.0 if o.side == OrderSide.BUY else -1.0
                rows.append({"filled_at": o.filled_at, "symbol": o.symbol, "signed_qty": sign * qty})
        if len(page) < 500:
            break
        after = page[-1].submitted_at
    fills = pd.DataFrame(rows, columns=["filled_at", "symbol", "signed_qty"])
    fills["date"] = session_dates(pd.to_datetime(fills["filled_at"], utc=True))
    return fills


def fetch_closes(symbols, start: pd.Timestamp) -> pd.DataFrame:
    fetcher = AlpacaDataFetcher()
    begin = (start - timedelta(days=10)).strftime("%Y-%m-%d")
    try:
        bars = fetcher.fetch_bars_batch(symbols, start=begin)
    except Exception as e:
        print(f"Batch bar request failed ({e}); fetching symbols one at a time.")
        bars = {}
        for s in symbols:
            try:
                bars[s] = fetcher.fetch_bars(s, start=begin)
            except Exception as e2:
                print(f"  no bars for {s}: {e2}")
    closes = pd.DataFrame({s: df["close"] for s, df in bars.items() if len(df)})
    closes.index = session_dates(closes.index)
    return closes.sort_index()


def main():
    parser = argparse.ArgumentParser(description="Score the live paper run vs its benchmark")
    parser.add_argument("--universe", default="universes/liquid_top200_2016.txt")
    parser.add_argument(
        "--start",
        default=None,
        help="Date of the first rebalance (YYYY-MM-DD). Default: the first LIVE "
        "rebalance in data/live/equity_log.csv",
    )
    parser.add_argument("--daily", action="store_true", help="Also print every session's row")
    args = parser.parse_args()

    start = pd.Timestamp(args.start) if args.start else first_live_rebalance()
    universe = resolve_universe(args.universe)

    client = TradingClient(
        os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY"), paper=True
    )
    equity = fetch_equity(client, start)
    fills = fetch_fills(client, start)

    symbols = sorted(set(universe) | set(fills["symbol"]))
    closes = fetch_closes(symbols, start)

    shares = holdings_from_fills(fills, closes.index)
    daily, summary = evaluate_paper_run(equity, closes, shares, universe, start)

    print(f"Paper run from {start.date()} | universe {args.universe} ({len(universe)} names)")
    print(f"Fills since start: {len(fills)} across {fills['symbol'].nunique()} symbols")

    # Reconcile rebuilt holdings with the account (catches missed fills, splits).
    rebuilt = fills.groupby("symbol")["signed_qty"].sum()
    rebuilt = rebuilt[rebuilt != 0]
    actual = pd.Series(
        {p.symbol: float(p.qty) for p in client.get_all_positions()}, dtype=float
    )
    diff = rebuilt.sub(actual, fill_value=0.0)
    diff = diff[diff.abs() > 1e-6]
    if diff.empty:
        print(f"Holdings reconcile with the account: {len(actual)} positions.")
    else:
        print("WARNING: rebuilt holdings differ from the account (rebuilt - actual):")
        print(diff.to_string())

    if summary["n_days"] == 0:
        print(
            "\nNo full sessions to score yet: returns start the session after the first "
            "rebalance, once its daily bar and closing equity are available."
        )
        return

    daily.to_csv(OUTPUT)
    s = summary
    print(f"\nSessions scored: {s['n_days']} ({s['first_date']} -> {s['last_date']})")
    print(f"  Book return                {s['book_return']:+.2%}")
    print(
        f"  Matched benchmark          {s['matched_return']:+.2%}"
        f"   (equal-weight universe {s['ew_return']:+.2%} x ~{s['avg_invested']:.0%} invested)"
    )
    print(f"  Excess return              {s['excess_return']:+.2%}")
    print(f"  Max drawdown (equity)      {s['max_drawdown']:.2%}")
    if "information_ratio" in s:
        print(f"  Tracking error (ann.)      {s['tracking_error']:.2%}")
        print(
            f"  Information ratio (ann.)   {s['information_ratio']:+.2f}"
            f"   (standard error ~{s['ir_standard_error']:.1f}; not beta-adjusted)"
        )
    print("\nBeta-adjusted (daily book return regressed on the equal-weight universe):")
    if np.isnan(s["beta"]):
        print("  Needs at least 3 sessions.")
    else:
        print(
            f"  Beta                       {s['beta']:.2f}"
            f"   (~{s['avg_invested']:.0%} invested; {RESEARCH_BETA:.2f} x that if the picks "
            "behave as in research)"
        )
        print(
            f"  Alpha (ann.)               {s['alpha']:+.2%}"
            f"   t-stat {s['alpha_tstat']:+.2f}  (research walk-forward t-stat "
            f"{RESEARCH_ALPHA_T:+.2f}; |t| < 2 is indistinguishable from zero)"
        )
        print(f"  Residual volatility (ann.) {s['residual_volatility']:.2%}")
        if s["n_days"] < MIN_SESSIONS_FOR_T:
            print(
                f"  Only {s['n_days']} sessions ({s['n_days'] - 2} degrees of freedom): the "
                f"alpha, beta and t-stat are noise until roughly {MIN_SESSIONS_FOR_T}+ sessions."
            )
    if args.daily:
        print("\n" + daily.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nDaily rows written to {OUTPUT}")


if __name__ == "__main__":
    main()
