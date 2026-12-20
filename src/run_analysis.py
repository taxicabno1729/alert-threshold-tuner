#!/usr/bin/env python3
"""Threshold tuning analysis -> results.json.

Time-split: thresholds are chosen on the first 80% of days and reported on the
held-out last 20%. That split is what makes the numbers honest — a threshold
picked on all the data flatters itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibration import brier_score, expected_calibration_error, reliability_curve
from src.tuning import (
    DEFAULT_GRID,
    REVIEW_COST_USD,
    capacity_threshold,
    confusion,
    cost_optimal,
    evaluate_mask,
    f1_optimal,
    rule_mask,
    segment_thresholds,
    segmented_mask,
    sweep,
    total_cost,
    tune_to_review_rate,
)

DATA = Path("data/scored_alerts.csv")
OUT = Path("results.json")
CAPACITY_PER_DAY = 150
BASELINE_AUTO_CLEAR = 0.772  # review 22.8% of alerts
DRIFT_SHIFT = 0.08
HARD_TYPE = "sanctions_proximity"
HEADROOM = 0.05


def split_by_time(df: pd.DataFrame):
    """Chronological split: first 80% of calendar days train, last 20% test."""
    dates = sorted(df["date"].unique())
    cut = dates[int(len(dates) * 0.8)]
    train = df[df["date"] < cut].reset_index(drop=True)
    test = df[df["date"] >= cut].reset_index(drop=True)
    return train, test, cut


def choose_thresholds(train: pd.DataFrame, days_train: float) -> dict:
    """Every threshold is derived from the training slice only."""
    sweep_train = sweep(
        train["score"].to_numpy(), train["label"].to_numpy(),
        train["amount_usd"].to_numpy(), days_train, DEFAULT_GRID, REVIEW_COST_USD,
    )
    review_rate = 1.0 - BASELINE_AUTO_CLEAR
    return {
        "sweep_train": sweep_train,
        "t_cost": float(cost_optimal(sweep_train)["threshold"]),
        "t_f1": float(f1_optimal(sweep_train)["threshold"]),
        "cap": capacity_threshold(
            train["score"].to_numpy(), days_train, CAPACITY_PER_DAY, DEFAULT_GRID, HEADROOM
        ),
        "t_base": float(tune_to_review_rate(train, review_rate, hard_type=None)),
        "t_tuned": float(tune_to_review_rate(train, review_rate, hard_type=HARD_TYPE)),
        "seg": segment_thresholds(train, review_rate, HARD_TYPE),
    }


def evaluate(df: pd.DataFrame, threshold: float, days: float) -> dict:
    c = confusion(df["score"].to_numpy(), df["label"].to_numpy(), float(threshold))
    cost = total_cost(
        df["score"].to_numpy(), df["label"].to_numpy(), df["amount_usd"].to_numpy(),
        float(threshold), REVIEW_COST_USD,
    )
    reviewed = c["tp"] + c["fp"]
    return {
        "threshold": float(threshold),
        **c,
        "reviewed": reviewed,
        "alerts_per_day": round(reviewed / days, 2),
        "auto_clear_rate": round(1.0 - reviewed / len(df), 4),
        "missed_fraud_loss": cost["missed_fraud_loss"],
        "review_cost": cost["review_cost"],
        "total_cost": cost["total_cost"],
    }


def main() -> int:
    df = pd.read_csv(DATA, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    dates = sorted(df["date"].unique())
    train, test, cut = split_by_time(df)
    days_train = float(len(set(train["date"])))
    days_test = float(len(set(test["date"])))

    chosen_t = choose_thresholds(train, days_train)
    t_cost, t_f1, t_cap = chosen_t["t_cost"], chosen_t["t_f1"], chosen_t["cap"]["threshold"]
    t_base, t_tuned, seg = chosen_t["t_base"], chosen_t["t_tuned"], chosen_t["seg"]
    sweep_train = chosen_t["sweep_train"]

    chosen = {
        "cost_optimal": {
            "threshold": t_cost,
            "train": evaluate(train, t_cost, days_train),
            "test": evaluate(test, t_cost, days_test),
        },
        "f1_optimal": {
            "threshold": t_f1,
            "train": evaluate(train, t_f1, days_train),
            "test": evaluate(test, t_f1, days_test),
        },
        "capacity": {
            "capacity_per_day": CAPACITY_PER_DAY,
            "effective_capacity_per_day": chosen_t["cap"]["effective_capacity_per_day"],
            "headroom": chosen_t["cap"]["headroom"],
            "threshold": t_cap,
            "train": evaluate(train, float(t_cap), days_train) if t_cap is not None else None,
            "test": evaluate(test, float(t_cap), days_test) if t_cap is not None else None,
        },
    }

    calibration = {}
    for name, part in (("train", train), ("test", test)):
        s = part["score"].to_numpy()
        y = part["label"].to_numpy()
        calibration[name] = {
            "brier": round(brier_score(s, y), 4),
            "ece": round(expected_calibration_error(s, y), 4),
            "reliability": reliability_curve(s, y),
        }

    shifted = np.clip(train["score"].to_numpy() + DRIFT_SHIFT, 0.0, 1.0)
    sweep_shifted = sweep(
        shifted, train["label"].to_numpy(), train["amount_usd"].to_numpy(),
        days_train, DEFAULT_GRID, REVIEW_COST_USD,
    )
    drift = {
        "shift": DRIFT_SHIFT,
        "cost_optimal_threshold_before": t_cost,
        "cost_optimal_threshold_after": float(cost_optimal(sweep_shifted)["threshold"]),
        "note": "scores shifted +0.08; labels and amounts unchanged. The recommended cut moves "
                "with the score distribution, so thresholds need re-deriving rather than freezing.",
    }

    review_rate = 1.0 - BASELINE_AUTO_CLEAR
    base_test = evaluate_mask(test, rule_mask(test, t_base), days_test)
    tuned_test = evaluate_mask(test, rule_mask(test, t_tuned, HARD_TYPE), days_test)

    seg_ts, seg_to = float(seg["segment_threshold"]), float(seg["other_threshold"])
    seg_test = evaluate_mask(test, segmented_mask(test, seg_ts, seg_to, HARD_TYPE), days_test)
    seg_train = evaluate_mask(train, segmented_mask(train, seg_ts, seg_to, HARD_TYPE), days_train)

    rule_tuning = {
        "target_auto_clear": BASELINE_AUTO_CLEAR,
        "target_review_rate": round(review_rate, 4),
        "baseline": {"threshold": round(t_base, 4), "test": base_test},
        "tuned": {
            "hard_rule": f"always review alert_type == {HARD_TYPE}",
            "threshold": round(t_tuned, 4),
            "test": tuned_test,
        },
        "segmented": {
            "hard_rule": f"separate threshold for {HARD_TYPE}",
            "segment_threshold": round(seg_ts, 4),
            "other_threshold": round(seg_to, 4),
            "train": seg_train,
            "test": seg_test,
        },
        "recall_gain_oos": round(tuned_test["recall"] - base_test["recall"], 4),
        "segmented_recall_gain_train": round(seg_train["recall"] - base_test["recall"], 4),
        "segmented_recall_gain_oos": round(seg_test["recall"] - base_test["recall"], 4),
        "conclusion": (
            "No rule change beat the global score threshold out of sample at the same review "
            f"budget: always-review changed recall by {tuned_test['recall'] - base_test['recall']:+.4f} "
            f"OOS and segmented thresholds by {seg_test['recall'] - base_test['recall']:+.4f} "
            f"(train {seg_train['recall'] - base_test['recall']:+.4f}). The first is redundant "
            "(those alerts already score high), the second overfits. The lever is the threshold "
            "level and the cost/capacity trade-off, not extra rules."
        ),
    }

    review_all = evaluate(test, 0.0, days_test)
    fp_avoided = {
        "vs_review_all": int(review_all["fp"] - chosen["cost_optimal"]["test"]["fp"]),
        "tuned_vs_baseline": int(base_test["fp"] - tuned_test["fp"]),
    }
    cost_comparison = {
        "review_all": review_all["total_cost"],
        "baseline_rule": base_test["total_cost"],
        "tuned_rule": tuned_test["total_cost"],
        "cost_optimal": chosen["cost_optimal"]["test"]["total_cost"],
        "capacity": chosen["capacity"]["test"]["total_cost"] if chosen["capacity"]["test"] else None,
    }
    savings = {
        "cost_optimal_vs_baseline": round(base_test["total_cost"] - chosen["cost_optimal"]["test"]["total_cost"], 2),
        "cost_optimal_vs_review_all": round(review_all["total_cost"] - chosen["cost_optimal"]["test"]["total_cost"], 2),
        "tuned_rule_vs_baseline": round(base_test["total_cost"] - tuned_test["total_cost"], 2),
        "note": "The train-chosen argmin is not reliably better out of sample: the cost curve is "
                "flat, so a threshold a few points off costs within a few percent. The robust "
                "saving is against reviewing everything.",
    }

    nearby = {
        str(t): round(
            total_cost(
                test["score"].to_numpy(), test["label"].to_numpy(),
                test["amount_usd"].to_numpy(), t, REVIEW_COST_USD,
            )["total_cost"],
            2,
        )
        for t in (0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12)
    }

    out = {
        "config": {
            "review_cost_usd": REVIEW_COST_USD,
            "capacity_per_day": CAPACITY_PER_DAY,
            "capacity_headroom": HEADROOM,
            "baseline_auto_clear": BASELINE_AUTO_CLEAR,
            "split": "first 80% days train, last 20% days test (thresholds chosen in-sample)",
            "cost_model": "missed fraud loses the full amount_usd; each reviewed alert costs "
                          f"${REVIEW_COST_USD:.0f}; reviewed fraud is prevented",
        },
        "dataset": {
            "n_alerts": int(len(df)),
            "days": int(len(dates)),
            "fraud_count": int(df["label"].sum()),
            "fraud_rate": round(float(df["label"].mean()), 4),
            "fraud_amount_total": round(float(df.loc[df["label"] == 1, "amount_usd"].sum()), 2),
            "avg_fraud_amount": round(float(df.loc[df["label"] == 1, "amount_usd"].mean()), 2),
        },
        "split": {
            "train_alerts": int(len(train)), "train_days": int(days_train), "cut_date": str(cut),
            "test_alerts": int(len(test)), "test_days": int(days_test),
        },
        "sweep": sweep_train,
        "chosen": chosen,
        "calibration": calibration,
        "drift": drift,
        "rule_tuning": rule_tuning,
        "fp_avoided": fp_avoided,
        "cost_comparison": cost_comparison,
        "savings": savings,
        "test_cost_by_threshold": nearby,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")

    print(f"wrote {OUT}")
    print(f"  fraud rate {out['dataset']['fraud_rate']}  train {len(train)} / test {len(test)}")
    print(f"  cost-optimal t={t_cost}  test recall={chosen['cost_optimal']['test']['recall']} "
          f"alerts/day={chosen['cost_optimal']['test']['alerts_per_day']} cost=${chosen['cost_optimal']['test']['total_cost']:,.0f}")
    print(f"  f1-optimal  t={t_f1}  test recall={chosen['f1_optimal']['test']['recall']} f1={chosen['f1_optimal']['test']['f1']}")
    print(f"  capacity t={t_cap}  test alerts/day={chosen['capacity']['test']['alerts_per_day'] if chosen['capacity']['test'] else None}")
    print(f"  baseline rule recall={base_test['recall']} -> hard-rule recall={tuned_test['recall']} "
          f"segmented recall={seg_test['recall']}")
    print(f"  drift: optimal threshold {drift['cost_optimal_threshold_before']} -> {drift['cost_optimal_threshold_after']}")
    print(f"  savings: {savings['cost_optimal_vs_baseline']} vs baseline, "
          f"{savings['cost_optimal_vs_review_all']} vs review-all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
