# alert-threshold-tuner

Where should a score threshold sit when alerts cost analyst time, misses cost money, and the queue has a capacity? This repo sweeps the threshold, costs both mistakes, and backtests the choice on a held-out time window.

Built for the risk-ops question that repeats across fraud/KYT roles: *precision–recall versus review capacity*. The deliverable is the trade-off table, not a single "best" threshold.

## Data

`data/scored_alerts.csv` — **synthetic** KYT-shaped alert stream (20,000 alerts, 60 days, 6.12% confirmed fraud, average fraud exposure $851.55). Fields: `alert_id, timestamp, alert_type, score, amount_usd, label`.

The score is a noisy model probability; `sanctions_proximity` alerts are genuinely higher risk. Generated deterministically by `scripts/generate_alerts.py` so every number reproduces. Swap in a real scored-alert export and the code runs unchanged.

## Time split

| | Days | Alerts | Cut date |
|---|---|---|---|
| Train | 48 | 15,924 | before 2026-11-18 |
| Test | 12 | 4,076 | 2026-11-18 onwards |

All thresholds are chosen on train and reported on test. Nothing in the test window touches the selection (enforced by a test that corrupts all test rows and asserts the thresholds don't move).

## Cost model

- Reviewed alert: **$45** analyst cost.
- Missed fraud: the full `amount_usd` is lost.
- Reviewed fraud: prevented (cost = review only).

`total_cost(t) = Σ missed fraud amount (score < t) + 45 × reviewed alerts (score ≥ t)`.

## Results (from `results.json`)

### Chosen thresholds

| Policy | Threshold | Test recall | Precision | Alerts/day | Auto-clear | OOS cost |
|---|---|---|---|---|---|---|
| Cost-optimal (train argmin) | 0.08 | 63.5% | 10.9% | 121.8 | 64.1% | $154,888 |
| F1-optimal | 0.20 | 32.9% | 28.8% | 24.0 | 92.8% | $179,812 |
| Capacity (150/day, 5% headroom) | 0.07 | **67.5%** | 9.6% | 136.8 | 59.7% | **$148,740** |
| Baseline rule (review 22.8% → 77.2% auto-clear) | 0.1115 | 54.4% | 14.7% | 77.8 | 77.1% | $152,680 |
| Review everything | 0 | 100% | 6.1% | 339.7 | 0% | $183,420 |

### What the cost curve actually says

| Threshold | 0.05 | 0.06 | 0.07 | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 |
|---|---|---|---|---|---|---|---|---|
| Test cost | $152.1k | $150.6k | **$148.7k** | $154.9k | $151.0k | **$148.7k** | $151.3k | $154.8k |

**The cost curve is flat and noisy** (≈4% band). The train-chosen "optimal" 0.08 is $2,208 (1.4%) more expensive out of sample than a fixed 77.2% auto-clear rule, and the OOS argmin is 0.07/0.10, not 0.08. The defensible claim is not "we found the optimal threshold" — it is that **any threshold in the 0.05–0.12 band saves ~$28.5k per 12 days versus reviewing everything** ($183.4k → $154.9k), while the fine-grained choice does not generalise. That is why the table, not the argmin, is the deliverable.

### Capacity

A 150 alerts/day queue (45% of volume). At exactly 100% utilisation the train-chosen threshold (0.06) produced **154.2 alerts/day on test** — volume drifted +2.4% and the queue breached. Adding a 5% headroom (effective 142.5/day) gives threshold 0.07, **136.8/day on test**, recall 67.5%. Capacity constraints need slack, not a knife edge.

### Calibration

| | Brier | ECE (10 bins) |
|---|---|---|
| Train | 0.0546 | 0.0167 |
| Test | 0.0548 | 0.0160 |

Scores are well calibrated in the aggregate, but precision at a threshold (10.9%) is far below the score's mean because of the 6.1% base rate — calibration is not the same as useful precision.

### Calibration drift moves the threshold

Shifting train scores up by +0.08 moves the cost-optimal cut from **0.08 → 0.16**. A threshold is a property of a score distribution, not a constant: when scores are recalibrated or drift, the cut must be re-derived, not frozen.

### Rule tuning at a fixed 77.2% auto-clear

| Rule | Threshold | Test recall | Precision | Auto-clear |
|---|---|---|---|---|
| Baseline (global score cut) | 0.1115 | 54.4% | 14.7% | 77.1% |
| + hard rule: always review `sanctions_proximity` | 0.1265 | 54.4% | 14.5% | 76.9% |
| + segmented thresholds (0.06 sanctions / 0.1177 rest) | — | 53.2% | 14.4% | 77.3% |

**No rule change improved OOS recall at the same review budget.** The always-review rule is redundant (those alerts already score high), and segmented thresholds gain +0.2pp on train but **lose −1.2pp out of sample** — a textbook overfit. The honest conclusion: when a score already ranks alerts well, extra rules mostly add complexity; the lever is the threshold level and the cost/capacity trade-off.

### False positives

- Cost-optimal threshold: 1,302 false positives in the 12-day test window.
- vs reviewing everything: **2,522 fewer false positives** (at 63.5% recall instead of 100%).

## Assumptions & limitations

- **Synthetic data.** Calibrated shapes, not a real venue; the method is what transfers.
- **Constant review cost $45**, no queueing effect or analyst fatigue; capacity is a hard count, not a service-time distribution.
- **Full loss on missed fraud, full recovery on reviewed fraud.** Real recovery is partial and review is not perfect (no FN among reviewed).
- **Labels arrive in time.** Real alert streams label late; delayed-label evaluation is the next step.
- **One score.** No segment-level calibration check beyond the two-threshold experiment.
- **12-day test window** — the OOS differences of a few percent are within sampling noise, which is the point.

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/generate_alerts.py     # rewrites data/scored_alerts.csv (deterministic)
python3 -m src.run_analysis            # writes results.json
python3 -m pytest -q                   # 21 tests
```

## Tests (`pytest -q` → 21 passed)

- Confusion counts/rates on known scores; recall and alert volume fall monotonically with the threshold, auto-clear rises.
- Cost formula on a hand-computed case; argmin/argmax selectors.
- Capacity threshold respects its effective budget and the next grid point breaches it.
- `tune_to_review_rate` hits the review budget with and without a hard rule; segmented masks agree with the budget.
- Calibration maths: Brier, ECE on perfect bins, reliability bin counts.
- `results.json`: schema, train argmin identity, monotone sweep, capacity respected OOS, savings/FP identities, drift direction.
- **No future-timestamp leakage**: corrupting every test-window row leaves all chosen thresholds unchanged; the split is chronological.
