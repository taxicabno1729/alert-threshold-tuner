"""Threshold sweeps: confusion metrics, alert volume, and a review-cost model."""
from __future__ import annotations

import numpy as np
import pandas as pd

REVIEW_COST_USD = 45.0
DEFAULT_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Confusion counts and derived rates for `score >= threshold` -> review."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
    }


def total_cost(
    scores: np.ndarray,
    labels: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost: float = REVIEW_COST_USD,
) -> dict:
    """Expected cost = missed fraud exposure + review cost for promoted alerts."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    amt = np.asarray(amounts, dtype=float)
    reviewed = s >= threshold
    missed = (~reviewed) & (y == 1)
    missed_loss = float(amt[missed].sum())
    review_total = float(reviewed.sum() * review_cost)
    return {
        "missed_fraud_loss": round(missed_loss, 2),
        "review_cost": round(review_total, 2),
        "total_cost": round(missed_loss + review_total, 2),
        "reviewed": int(reviewed.sum()),
    }


def sweep(
    scores: np.ndarray,
    labels: np.ndarray,
    amounts: np.ndarray,
    days: float,
    grid: np.ndarray = DEFAULT_GRID,
    review_cost: float = REVIEW_COST_USD,
) -> list[dict]:
    """Metrics at every threshold in the grid.

    recall and alert volume are monotone non-increasing in the threshold;
    that property is asserted in the tests.
    """
    n = len(scores)
    rows = []
    for t in grid:
        c = confusion(scores, labels, float(t))
        cost = total_cost(scores, labels, amounts, float(t), review_cost)
        reviewed = c["tp"] + c["fp"]
        rows.append(
            {
                "threshold": float(t),
                **c,
                "alerts_per_day": round(reviewed / days, 2),
                "auto_clear_rate": round(1.0 - reviewed / n, 4),
                "missed_fraud_loss": cost["missed_fraud_loss"],
                "review_cost": cost["review_cost"],
                "total_cost": cost["total_cost"],
            }
        )
    return rows


def cost_optimal(sweep_rows: list[dict]) -> dict:
    """Row with the lowest expected total cost."""
    return min(sweep_rows, key=lambda r: r["total_cost"])


def f1_optimal(sweep_rows: list[dict]) -> dict:
    return max(sweep_rows, key=lambda r: r["f1"])


def capacity_threshold(
    scores: np.ndarray,
    days: float,
    capacity_per_day: float,
    grid: np.ndarray = DEFAULT_GRID,
    headroom: float = 0.05,
) -> dict:
    """Lowest threshold whose alert volume fits daily review capacity.

    A `headroom` fraction is withheld: alert volume drifts between periods, so
    a threshold tuned at exactly 100% of capacity overshoots on live days.
    """
    s = np.asarray(scores, dtype=float)
    effective = capacity_per_day * (1.0 - headroom)
    chosen = None
    for t in grid:  # ascending threshold -> volume falls
        apd = float(np.sum(s >= t)) / days
        if apd <= effective:
            chosen = float(t)
            break
    return {
        "capacity_per_day": capacity_per_day,
        "effective_capacity_per_day": round(effective, 2),
        "headroom": headroom,
        "threshold": chosen,
    }


def segment_thresholds(
    df: pd.DataFrame,
    review_rate: float,
    hard_type: str,
    grid: np.ndarray | None = None,
) -> dict:
    """Two thresholds (one for `hard_type`, one for the rest) at a fixed review budget.

    Returns the pair that maximises in-sample true positives. Used to check
    whether segment-aware rules beat a single global threshold out of sample.
    """
    if grid is None:
        grid = np.round(np.arange(0.01, 0.51, 0.01), 2)
    is_hard = df["alert_type"].to_numpy() == hard_type
    scores = df["score"].to_numpy()
    labels = df["label"].to_numpy()
    budget = review_rate * len(df)
    rest = scores[~is_hard]

    best_tp, best_ts, best_to = -1, None, None
    for ts in grid:
        m_s = is_hard & (scores >= ts)
        rem = budget - int(m_s.sum())
        if rem <= 0 or rem >= len(rest):
            continue
        t_o = float(np.quantile(rest, 1.0 - rem / len(rest)))
        m_o = (~is_hard) & (scores >= t_o)
        tp = int(np.sum((m_s | m_o) & (labels == 1)))
        if tp > best_tp:
            best_tp, best_ts, best_to = tp, float(ts), t_o
    return {
        "segment_threshold": best_ts,
        "other_threshold": best_to,
        "train_tp": best_tp,
    }


def rule_mask(
    df: pd.DataFrame,
    threshold: float,
    hard_type: str | None = None,
) -> np.ndarray:
    """Review decision: score >= threshold, optionally OR a hard rule on alert_type."""
    mask = df["score"].to_numpy() >= threshold
    if hard_type is not None:
        mask = mask | (df["alert_type"].to_numpy() == hard_type)
    return mask


def segmented_mask(
    df: pd.DataFrame,
    seg_threshold: float,
    other_threshold: float,
    hard_type: str,
) -> np.ndarray:
    """Review decision with a separate threshold for one alert type."""
    is_hard = df["alert_type"].to_numpy() == hard_type
    s = df["score"].to_numpy()
    return np.where(is_hard, s >= seg_threshold, s >= other_threshold)


def evaluate_mask(df: pd.DataFrame, mask: np.ndarray, days: float) -> dict:
    y = df["label"].to_numpy()
    amt = df["amount_usd"].to_numpy()
    tp = int(np.sum(mask & (y == 1)))
    fp = int(np.sum(mask & (y == 0)))
    fn = int(np.sum(~mask & (y == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    missed_loss = float(amt[(~mask) & (y == 1)].sum())
    return {
        "reviewed": int(mask.sum()),
        "alerts_per_day": round(int(mask.sum()) / days, 2),
        "auto_clear_rate": round(1.0 - mask.mean(), 4),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "missed_fraud_loss": round(missed_loss, 2),
        "review_cost": round(int(mask.sum()) * REVIEW_COST_USD, 2),
        "total_cost": round(missed_loss + int(mask.sum()) * REVIEW_COST_USD, 2),
    }


def tune_to_review_rate(
    df: pd.DataFrame,
    review_rate: float,
    hard_type: str | None = None,
) -> float:
    """Threshold so that the rule reviews exactly `review_rate` of alerts.

    Without a hard type: the (1 - review_rate) quantile of score.
    With a hard type: that type's alerts are always reviewed, and the threshold
    is set on the rest so total reviews still equal `review_rate`.
    """
    scores = df["score"].to_numpy()
    if hard_type is None:
        return float(np.quantile(scores, 1.0 - review_rate))
    is_hard = df["alert_type"].to_numpy() == hard_type
    p_hard = float(is_hard.mean())
    budget = review_rate - p_hard
    if budget <= 0:
        return 1.0  # hard rule alone exceeds the review budget
    rest = scores[~is_hard]
    frac_rest = budget / (1.0 - p_hard)
    return float(np.quantile(rest, 1.0 - frac_rest))
