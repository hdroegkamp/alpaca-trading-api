# Research log

Each entry is written **before** its runs, so the configurations and the pass bar are fixed in
advance. Results are appended afterwards and never edited in place. Only data before the
untouched hold-out (2025-05-01) is used, unless an entry says otherwise.

## 2026-12-11 — Volatility-neutral labels for the pooled RF

**Motivation.** The live pooled RF uses a raw 21-day forward-return label (top and bottom 20% of
each date). Its first live book (2026-12-04 signal) put 24 of 39 picks in the universe's
top volatility quintile. The median 60-day volatility was 48% for the picks against 31% for the
universe. The suspicion is that the label rewards volatility and market beta instead of stock
selection.

**Fixed setup (all runs).** Universe `liquid_top200_2016`. Label horizon 21 days, rebalance
every 21 days. Long-only top 20%, equal weight. RF 200 trees, depth 5, min leaf 30. 10
expanding walk-forward folds with a 21-day embargo. Commission 0.001. Hold-out from 2025-05-01
excluded. Trailing beta to the equal-weight universe over 252 days. Trailing volatility over
63 days.

**Runs.**
- **Baseline** (diagnostic only, not a candidate): raw label, raw features. Reproduces the
  current method (net IR 0.28 on 2026-10-28).
- **Candidate C**: label = (forward return − β × equal-weight universe forward return) ÷
  (idiosyncratic volatility × √21). Features are percentile-ranked within each date.
- **Candidate D+A**: label = forward return − β × universe forward return, with top and bottom
  20% taken *within each of 5 trailing-volatility groups* per date. Features are
  percentile-ranked within each date.

**Pass bar (per candidate), fixed in advance.**
1. Stitched net IR > 0.5. This is the existing method gate.
2. Volatility neutrality: mean per-date Spearman correlation of score with trailing volatility
   inside ±0.10, and the picks' mean volatility percentile between 40% and 60%.

A candidate must clear both. If neither does, accept that neutralising volatility does not
reveal an edge in this feature set. Keep the hold-out unspent and leave the live run as it is.
If both pass, prefer the one with higher net IR. Its hold-out test is a separate, later
decision.

### Results (2026-12-11, logs in `logs/volneutral_{baseline,C,DA}.txt`)

| Run | Net IR | Folds IR > 0 | IC vs fwd return (t) | IC vs residual (t) | Spearman(score, vol) | Picks' vol pct | Picks' beta |
|---|---|---|---|---|---|---|---|
| Baseline | 0.38 | 6/10 | +0.006 (0.37) | −0.008 (−0.57) | +0.32 | 70% | 1.20 |
| C | −0.16 | 2/10 | +0.001 (0.07) | +0.027 (1.60) | −0.61 | 24% | 0.75 |
| D+A | −0.25 | 5/10 | +0.008 (0.46) | +0.009 (0.57) | −0.03 | 53% | 0.99 |

IR standard error is about 0.35. The 2026-10-28 baseline gave an IR of 0.28; today's 0.38 differs because the
archive was re-downloaded on 2026-12-07 with fresh dividend adjustments. The difference is within noise.

**Verdict: neither candidate passes.** C fails both parts of the bar: it overshoots into low-volatility,
low-beta picks. D+A is volatility-neutral but has a net IR of −0.25. The hold-out stays unspent.

**What it shows.**
- The baseline's positive IR comes from a beta and volatility tilt (beta 1.20, 53% of picks in the top
  volatility quintile) during a mostly rising market. Its score has no skill against residual returns.
- Once the book is beta- and volatility-neutral (D+A), the technical features show no stock-selection edge.
- C's residual IC (t 1.6) is the low-beta anomaly. That anomaly was already screened in `signal_eda.py`
  (`beta_252`, `vol_60`), where it didn't clear the bar. It was not pre-registered here, so it should not be
  chased.
- The gate's IR is measured against the equal-weight universe without adjusting for beta. It rewards
  high-beta books in up-markets and punishes low-beta books. A beta-adjusted alpha (with its t-stat) would be
  a fairer gate metric.

## 2026-12-14 — Gate metric changed to beta-adjusted alpha

**Change (no new candidate).** For long-only books, the promotion gates and `evaluate_walk_forward.py` now
regress the book's daily net return on the equal-weight universe's (`PerformanceMetrics.alpha_beta`). The
gate metric is the intercept's t-stat. The walk-forward bar is t > 2.0 (`--wf-min-alpha-t`). Over the
~2,000 out-of-sample days here that is about a beta-adjusted IR (appraisal ratio) of 0.7, stricter than the
old IR > 0.5. The holdout artifact gate needs t > 0 (`--min-alpha-t`). The IR is still reported, but it is no
longer the pass bar. `evaluate_paper_run.py` reports the same regression.

**Reason.** See the 2026-12-11 verdict: the IR credits a book for holding higher-beta stocks than the universe
while the market rises.

**The three 2026-12-11 runs, rescored with no other change** (logs in `logs/alpha_{baseline,C,DA}.txt`;
the IRs reproduce exactly):

| Run | Net IR | Net alpha / yr | Alpha t (net) | Alpha t (gross) | Beta | Folds alpha > 0 | Random null alpha t, 5th–95th |
|---|---|---|---|---|---|---|---|
| Baseline | 0.38 | +0.4% | +0.14 | +0.58 | 1.23 | 4/10 | −2.97 to +0.34 |
| C | −0.16 | +1.9% | +0.81 | +1.32 | 0.78 | 6/10 | −2.60 to +0.66 |
| D+A | −0.25 | −3.0% | −1.05 | −0.43 | 1.07 | 5/10 | −2.60 to +0.66 |

**Reading.** Under the new bar all three fail, so the 2026-12-11 verdict stands. The baseline's IR of 0.38
becomes an alpha t of 0.14: its edge was beta. C ranks above the baseline on alpha, the reverse of the IR
ranking, which confirms the old metric punished low-beta books. C is still far from t > 2, and it is the
low-beta anomaly, already screened. The random null's alpha t centres near −1.2 because random books
churn and pay costs. This is not a new candidate and the hold-out stays unspent.

## 2026-12-14 — ETF trend-following allocation, version 1 (pre-registration)

Written before any backtest of this strategy. No ETF returns have been looked at for this entry.

**Motivation.** Stock selection with technical features on large US caps showed no beta-adjusted alpha
(entries above). Time-series trend-following across asset classes is a different and well-documented
return source (Moskowitz, Ooi and Pedersen 2012; Hurst, Ooi and Pedersen 2017). Its main documented
benefit is cutting exposure during long bear markets, not beating stocks in bull markets. So this test
asks a risk question: does trend timing improve on simply holding the same assets?

**Fixed setup.**
- **Risky assets (8):** SPY, EFA, EEM (equities); TLT, IEF (Treasuries); GLD (gold); DBC (commodities);
  VNQ (real estate). **Cash:** SHY. Prices are split- and dividend-adjusted, so returns are total returns
  (the local archive already is: `adjustment=all`).
- **Signal, on each month's last trading day:** an asset is in trend if its trailing 252-day total
  return is greater than SHY's over the same 252 days.
- **Weights:** inverse 63-day volatility of daily returns across all 8 risky assets,
  `w_i = (1/vol_i) / sum_j (1/vol_j)`. Out-of-trend assets get 0 and their weight goes to SHY. Long-only,
  no leverage, no portfolio volatility target.
- **Execution:** weights computed at the month-end close take effect from the **next** session's
  close (a one-day lag, more conservative than the live 09:35 fill). Weights drift with prices between
  rebalances.
- **Costs:** 0.001 of turnover, the same as the stock research.
- **Primary period:** first month-end with 252 days of history (2017-01-31) to 2025-04-30. The hold-out
  from 2025-05-01 is excluded.
- **Extended period (once longer history is pulled):** the same rules, from the first month-end on which
  all 9 ETFs have 252 days of history (about 2007-03, limited by DBC's 2006 inception) to 2025-04-30.
  The extended source must match the local archive on the overlap (2016–2025 daily returns) before it
  is used.

**Benchmarks.**
- **Static mix (the comparison that decides the result):** the same 8 assets, inverse-volatility
  weights, always fully invested, the same monthly rebalance, lag and costs. It differs from the
  strategy only in the timing.
- **Context only:** 60/40 SPY/IEF rebalanced monthly; SPY.

**Pass bar, fixed in advance.** All are net of costs and measured against the static mix. They must
all hold on the primary period and, once it exists, on the extended period.
1. Max drawdown no more than two-thirds of the static mix's (at least one-third smaller).
2. Sharpe ratio at least the static mix's.
3. 2022 calendar-year return above the static mix's. On the extended period, also 2008.

**Reported but not part of the bar:**
- Alpha t-stat from regressing the strategy on the static mix. Over about 8 years a realistic edge
  gives t ≈ 1–1.5, so t > 2 would reject real effects.
- Return, volatility, Sharpe and drawdown against all three benchmarks.
- Behaviour in 2018 Q4 and March 2020; average cash weight; turnover; correlation with the pooled-RF
  stock book.
- Robustness, reported only, which cannot rescue a failure: a 10-month moving-average signal, and
  126- and 189-day lookbacks.

**Decision.**
- If it passes on every period: the 2025-05-01 hold-out may be spent as one confirmation test of this
  exact configuration. A paper run is a separate decision after that.
- If it fails: record it, and do not tune the lookback, weights or asset list to rescue it.
