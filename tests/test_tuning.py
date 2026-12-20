"""Threshold-sweep metrics, cost model and constraint logic on synthetic inputs."""
import numpy as np
import pandas as pd

from src.tuning import (
    capacity_threshold,
    confusion,
    cost_optimal,
    f1_optimal,
    rule_mask,
    segment_thresholds,
    segmented_mask,
    sweep,
    total_cost,
    tune_to_review_rate,
)


def test_confusion_counts_and_rates():
    s = np.array([0.9, 0.8, 0.3, 0.2])
    y = np.array([1, 0, 1, 0])
    c = confusion(s, y, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["precision"] == 0.5 and c["recall"] == 0.5 and c["f1"] == 0.5
    assert c["fpr"] == 0.5


def test_recall_and_volume_fall_monotonically_with_threshold():
    rng = np.random.default_rng(0)
    n = 4000
    labels = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.random(n) * 0.5 + labels * 0.3, 0, 1)
    amounts = rng.lognormal(6, 0.5, n)
    rows = sweep(scores, labels, amounts, days=20.0)

    recalls = [r["recall"] for r in rows]
    apd = [r["alerts_per_day"] for r in rows]
    autos = [r["auto_clear_rate"] for r in rows]
    assert all(recalls[i] >= recalls[i + 1] for i in range(len(recalls) - 1))
    assert all(apd[i] >= apd[i + 1] for i in range(len(apd) - 1))
    assert all(autos[i] <= autos[i + 1] for i in range(len(autos) - 1))


def test_total_cost_formula_on_known_case():
    # threshold 0.5 reviews the 0.9 alert only; misses the 0.1 fraud ($200)
    cost = total_cost(
        np.array([0.9, 0.1]), np.array([1, 1]), np.array([100.0, 200.0]),
        threshold=0.5, review_cost=45.0,
    )
    assert cost["missed_fraud_loss"] == 200.0
    assert cost["review_cost"] == 45.0
    assert cost["total_cost"] == 245.0
    assert cost["reviewed"] == 1


def test_cost_optimal_and_f1_optimal_pick_rows():
    rows = [
        {"threshold": 0.1, "total_cost": 300.0, "f1": 0.2},
        {"threshold": 0.2, "total_cost": 100.0, "f1": 0.3},
        {"threshold": 0.3, "total_cost": 200.0, "f1": 0.5},
    ]
    assert cost_optimal(rows)["threshold"] == 0.2
    assert f1_optimal(rows)["threshold"] == 0.3


def test_capacity_constraint_respected_with_headroom():
    scores = np.linspace(0, 1, 10_000)
    cap = capacity_threshold(scores, days=10.0, capacity_per_day=100.0, headroom=0.05)
    t = cap["threshold"]
    assert t is not None
    alerts_per_day = float(np.sum(scores >= t)) / 10.0
    assert alerts_per_day <= cap["effective_capacity_per_day"]
    # the next-lower grid point would breach the capacity
    assert float(np.sum(scores >= t - 0.01)) / 10.0 > cap["effective_capacity_per_day"]


def _toy_df():
    rng = np.random.default_rng(1)
    n = 1000
    types = rng.choice(["sanctions_proximity", "velocity"], size=n, p=[0.2, 0.8])
    labels = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.random(n) * 0.4 + labels * 0.25, 0, 1)
    return pd.DataFrame(
        {"alert_type": types, "score": scores, "label": labels, "amount_usd": 500.0}
    )


def test_tune_to_review_rate_hits_budget_without_hard_rule():
    df = _toy_df()
    t = tune_to_review_rate(df, 0.228)
    rate = float((df["score"] >= t).mean())
    assert abs(rate - 0.228) < 0.01


def test_tune_to_review_rate_hits_budget_with_hard_rule():
    df = _toy_df()
    t = tune_to_review_rate(df, 0.228, hard_type="sanctions_proximity")
    mask = rule_mask(df, t, "sanctions_proximity")
    assert abs(float(mask.mean()) - 0.228) < 0.01


def test_segment_thresholds_and_mask_agree():
    df = _toy_df()
    seg = segment_thresholds(df, 0.228, "sanctions_proximity")
    assert seg["segment_threshold"] is not None
    mask = segmented_mask(
        df, float(seg["segment_threshold"]), float(seg["other_threshold"]), "sanctions_proximity"
    )
    assert abs(float(mask.mean()) - 0.228) < 0.02
