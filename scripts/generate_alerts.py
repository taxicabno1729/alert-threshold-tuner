#!/usr/bin/env python3
"""Generate a deterministic scored-alert stream (synthetic, KYT-shaped).

20,000 alerts over 60 days. Each row: alert_id, timestamp, alert_type,
score (model risk probability), amount_usd (exposure), label (1 = confirmed
fraud). The score is the latent probability plus noise, so calibration and
threshold trade-offs can be measured rather than assumed.

    python3 scripts/generate_alerts.py
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

N_ALERTS = 20_000
DAYS = 60
START = datetime(2026, 10, 1)
OUT = Path("data/scored_alerts.csv")
REVIEW_COST_USD = 45.0  # analyst cost per reviewed alert

TYPES = ["velocity", "rapid_cashout", "structuring", "new_counterparty", "sanctions_proximity"]
WEIGHTS = [0.30, 0.25, 0.20, 0.15, 0.10]
# sanctions proximity is genuinely higher risk; the rest are near baseline
TYPE_EFFECT = {
    "velocity": 0.0,
    "rapid_cashout": 0.1,
    "structuring": 0.35,
    "new_counterparty": 0.0,
    "sanctions_proximity": 1.6,
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> int:
    rng = np.random.default_rng(20)
    types = rng.choice(TYPES, size=N_ALERTS, p=WEIGHTS)
    effects = np.array([TYPE_EFFECT[t] for t in types])
    z = -3.5 + effects + rng.normal(0.0, 1.0, N_ALERTS)
    p = _sigmoid(z)
    labels = (rng.random(N_ALERTS) < p).astype(int)
    # noisy score: the model sees the true probability plus error
    score = np.clip(p + rng.normal(0.0, 0.06, N_ALERTS), 1e-4, 0.999)

    # exposure: frauds are larger tickets (median ~ $600); clean alerts small
    amount = np.where(
        labels == 1,
        rng.lognormal(6.4, 0.8, N_ALERTS),
        rng.lognormal(5.0, 0.9, N_ALERTS),
    )

    day_offsets = rng.integers(0, DAYS, N_ALERTS)
    sec_offsets = rng.integers(0, 86_400, N_ALERTS)

    rows = []
    for i in range(N_ALERTS):
        ts = START + timedelta(days=int(day_offsets[i]), seconds=int(sec_offsets[i]))
        rows.append(
            {
                "alert_id": f"{i + 1:06d}",
                "timestamp": ts.isoformat(),
                "alert_type": str(types[i]),
                "score": round(float(score[i]), 6),
                "amount_usd": round(float(amount[i]), 2),
                "label": int(labels[i]),
            }
        )

    rows.sort(key=lambda r: r["timestamp"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fraud = sum(r["label"] for r in rows)
    print(f"wrote {OUT}: {len(rows)} alerts, {fraud} fraud ({fraud/len(rows):.2%}), "
          f"days {START.date()} -> {(START + timedelta(days=DAYS - 1)).date()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
