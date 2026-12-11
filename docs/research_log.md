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
