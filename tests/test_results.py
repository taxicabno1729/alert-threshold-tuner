"""results.json schema, internal consistency, and no future-timestamp leakage."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

import sys

sys.path.insert(0, str(ROOT))


def _res() -> dict:
    return json.loads((ROOT / "results.json").read_text())


def _df() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "scored_alerts.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    return df


def test_schema_keys_present():
    r = _res()
    for k in (
        "config", "dataset", "split", "sweep", "chosen", "calibration", "drift",
        "rule_tuning", "fp_avoided", "cost_comparison", "savings",
    ):
        assert k in r
    assert set(r["chosen"]) == {"cost_optimal", "f1_optimal", "capacity"}


def test_cost_optimal_is_the_sweep_argmin_on_train():
    r = _res()
    best = min(r["sweep"], key=lambda x: x["total_cost"])
    assert best["threshold"] == r["chosen"]["cost_optimal"]["threshold"]
    assert r["chosen"]["cost_optimal"]["train"]["total_cost"] == best["total_cost"]


def test_sweep_is_monotone_in_results():
    sweep = _res()["sweep"]
    recalls = [x["recall"] for x in sweep]
    apd = [x["alerts_per_day"] for x in sweep]
    assert all(recalls[i] >= recalls[i + 1] for i in range(len(recalls) - 1))
    assert all(apd[i] >= apd[i + 1] for i in range(len(apd) - 1))


def test_capacity_respected_out_of_sample():
    r = _res()
    cap = r["chosen"]["capacity"]
    assert cap["threshold"] is not None
    assert cap["train"]["alerts_per_day"] <= cap["effective_capacity_per_day"]
    # the 5% headroom exists because live volume ran higher than train
    assert cap["test"]["alerts_per_day"] <= r["config"]["capacity_per_day"]


def test_savings_and_fp_identities():
    r = _res()
    costs = r["cost_comparison"]
    s = r["savings"]
    assert abs(s["cost_optimal_vs_review_all"] - (costs["review_all"] - costs["cost_optimal"])) < 0.01
    assert abs(s["cost_optimal_vs_baseline"] - (costs["baseline_rule"] - costs["cost_optimal"])) < 0.01
    assert abs(s["tuned_rule_vs_baseline"] - (costs["baseline_rule"] - costs["tuned_rule"])) < 0.01

    fp = r["fp_avoided"]
    # review-all false positives = every clean alert in the test window
    test_rows = r["split"]["test_alerts"]
    fraud_test = r["chosen"]["cost_optimal"]["test"]["tp"] + r["chosen"]["cost_optimal"]["test"]["fn"]
    assert fp["vs_review_all"] == (test_rows - fraud_test) - r["chosen"]["cost_optimal"]["test"]["fp"]


def test_drift_moves_threshold_up():
    d = _res()["drift"]
    assert d["cost_optimal_threshold_after"] > d["cost_optimal_threshold_before"]


def test_rule_tuning_gains_are_consistent():
    rt = _res()["rule_tuning"]
    base = rt["baseline"]["test"]["recall"]
    assert abs(rt["recall_gain_oos"] - (rt["tuned"]["test"]["recall"] - base)) < 1e-9
    assert abs(rt["segmented_recall_gain_oos"] - (rt["segmented"]["test"]["recall"] - base)) < 1e-9
    assert rt["conclusion"]


def test_split_is_chronological():
    df = _df()
    cut = pd.Timestamp(_res()["split"]["cut_date"]).date()
    train = df[df["date"] < cut]
    test = df[df["date"] >= cut]
    assert train["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(test) == len(df)


def test_no_future_timestamp_leakage_in_thresholds():
    """Corrupting everything in the test window must not move any chosen threshold."""
    from src.run_analysis import choose_thresholds, split_by_time

    df = _df()
    train, test, cut = split_by_time(df)
    days_train = float(len(set(train["date"])))
    before = choose_thresholds(train, days_train)

    corrupted = df.copy()
    is_test = corrupted["date"] >= cut
    corrupted.loc[is_test, "score"] = 0.0
    corrupted.loc[is_test, "label"] = 1 - corrupted.loc[is_test, "label"]
    corrupted.loc[is_test, "amount_usd"] = 1_000_000.0

    train2, _, cut2 = split_by_time(corrupted)
    after = choose_thresholds(train2, days_train)
    assert cut2 == cut
    assert before["t_cost"] == after["t_cost"]
    assert before["t_f1"] == after["t_f1"]
    assert before["t_base"] == after["t_base"]
    assert before["t_tuned"] == after["t_tuned"]
    assert before["cap"]["threshold"] == after["cap"]["threshold"]
    assert before["seg"]["segment_threshold"] == after["seg"]["segment_threshold"]
