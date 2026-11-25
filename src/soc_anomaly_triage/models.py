"""Head-to-head anomaly detection benchmark and cost-sensitive threshold optimizer.

Strict 3-way temporal split (zero lookahead / zero label leakage):
  - Train (days 1-18):       Unsupervised fit of scalers, baselines, and Isolation Forest
  - Calibration (days 19-30): Cost-matrix threshold selection (EUR 25 FP vs EUR 2,500 FN)
  - Holdout Test (days 31-45): Out-of-time evaluation of all detectors and frozen thresholds
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: list[str] = [
    "failed_logins",
    "failed_login_ratio",
    "unique_ips",
    "max_geo_km",
    "off_hours_ratio",
    "total_egress_mb",
    "sensitive_access_count",
    "priv_esc_count",
    "egress_vs_baseline_ratio",
    "sensitive_vs_baseline_ratio",
    "unique_ips_delta",
    "off_hours_delta",
]


@dataclass(frozen=True)
class CostMatrix:
    """Security Operations Center (SOC) asymmetric misclassification cost model (EUR)."""

    false_positive_eur: float = 25.0
    false_negative_eur: float = 2500.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None,
    cost_matrix: CostMatrix,
) -> dict[str, Any]:
    """Compute classification metrics and expected SOC operational cost."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    pr_auc = (
        float(average_precision_score(y_true, scores))
        if scores is not None and len(np.unique(y_true)) > 1
        else None
    )
    total_cost = round(fp * cost_matrix.false_positive_eur + fn * cost_matrix.false_negative_eur, 2)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alerts_raised": tp + fp,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "total_cost_eur": total_cost,
    }


def apply_static_siem_rules(df: pd.DataFrame) -> np.ndarray:
    """Traditional static SIEM rule baseline (hard thresholds without user baselines)."""
    flagged = (
        (df["failed_logins"] >= 6)
        | (df["total_egress_mb"] >= 500.0)
        | ((df["off_hours_ratio"] >= 0.45) & (df["priv_esc_count"] >= 1))
        | (df["max_geo_km"] >= 500.0)
    )
    return flagged.astype(int).to_numpy()


def compute_zscore_anomaly_scores(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> np.ndarray:
    """Compute multivariate positive-tail L2 Z-score fitted strictly on training days."""
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLUMNS].to_numpy(dtype=float))
    z_eval = scaler.transform(eval_df[FEATURE_COLUMNS].to_numpy(dtype=float))
    # Only upward/risky deviations contribute (positive tail)
    z_pos = np.clip(z_eval, 0.0, None)
    return np.sqrt(np.mean(z_pos**2, axis=1))


def optimize_cost_threshold(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    cost_matrix: CostMatrix,
) -> tuple[float, pd.DataFrame]:
    """Sweep candidate score cutoffs on the validation window to minimize total SOC cost."""
    quantiles = np.linspace(0.65, 0.995, 120)
    candidates = np.unique(np.quantile(val_scores, quantiles))
    rows: list[dict[str, Any]] = []
    best_thresh = float(candidates[0])
    best_cost = float("inf")
    best_f1 = -1.0

    for thresh in candidates:
        preds = (val_scores >= thresh).astype(int)
        metrics = evaluate_predictions(y_val, preds, val_scores, cost_matrix)
        cost = metrics["total_cost_eur"]
        rows.append(
            {
                "threshold": round(float(thresh), 5),
                "total_cost_eur": cost,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "alerts_raised": metrics["alerts_raised"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
            }
        )
        # Prefer strictly lower cost; break ties by higher F1 (fewer false positives)
        if cost < best_cost or (cost == best_cost and metrics["f1"] > best_f1):
            best_cost = cost
            best_f1 = metrics["f1"]
            best_thresh = float(thresh)

    return best_thresh, pd.DataFrame(rows)


def run_benchmark(
    features_df: pd.DataFrame,
    cost_matrix: CostMatrix | None = None,
    train_end_day: int = 18,
    val_end_day: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full 3-way temporal benchmark and return verified holdout results."""
    cm = cost_matrix or CostMatrix()

    train_df = features_df[features_df["day_num"] <= train_end_day].copy()
    val_df = features_df[
        (features_df["day_num"] > train_end_day) & (features_df["day_num"] <= val_end_day)
    ].copy()
    test_df = features_df[features_df["day_num"] > val_end_day].copy()

    y_val = val_df["is_incident"].to_numpy(dtype=int)
    y_test = test_df["is_incident"].to_numpy(dtype=int)

    # 1) Static SIEM Rules
    static_test_pred = apply_static_siem_rules(test_df)
    static_metrics = evaluate_predictions(y_test, static_test_pred, None, cm)

    # 2) Statistical Z-Score Baseline (threshold tuned on validation cost)
    z_val_scores = compute_zscore_anomaly_scores(train_df, val_df)
    z_test_scores = compute_zscore_anomaly_scores(train_df, test_df)
    z_opt_thresh, _ = optimize_cost_threshold(y_val, z_val_scores, cm)
    z_test_pred = (z_test_scores >= z_opt_thresh).astype(int)
    z_metrics = evaluate_predictions(y_test, z_test_pred, z_test_scores, cm)
    z_metrics["threshold"] = round(z_opt_thresh, 5)

    # 3) Isolation Forest (unsupervised fit on days 1-18 ONLY)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=float))
    x_val = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=float))
    x_test = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=float))

    iso = IsolationForest(
        n_estimators=250,
        max_samples="auto",
        contamination=0.02,
        random_state=seed,
    )
    iso.fit(x_train)

    # Invert decision_function so higher score = more anomalous
    iso_val_scores = -iso.decision_function(x_val)
    iso_test_scores = -iso.decision_function(x_test)

    # Compare default sklearn cutoff (decision_function < 0 => score > 0) vs cost-tuned cutoff
    iso_default_pred = (iso_test_scores > 0.0).astype(int)
    iso_default_metrics = evaluate_predictions(y_test, iso_default_pred, iso_test_scores, cm)
    iso_default_metrics["threshold"] = 0.0

    iso_opt_thresh, cost_curve_df = optimize_cost_threshold(y_val, iso_val_scores, cm)
    iso_tuned_pred = (iso_test_scores >= iso_opt_thresh).astype(int)
    iso_tuned_metrics = evaluate_predictions(y_test, iso_tuned_pred, iso_test_scores, cm)
    iso_tuned_metrics["threshold"] = round(iso_opt_thresh, 5)

    # Attack-type recall breakdown on holdout test set
    attack_recall: dict[str, dict[str, float]] = {}
    for attack_type in ("credential_stuffing", "off_hours_priv_esc", "slow_exfiltration"):
        mask = (test_df["attack_type"] == attack_type).to_numpy()
        total_n = int(np.sum(mask))
        if total_n == 0:
            continue
        attack_recall[attack_type] = {
            "count": total_n,
            "static_rules": round(float(np.mean(static_test_pred[mask] == 1)), 4),
            "zscore_baseline": round(float(np.mean(z_test_pred[mask] == 1)), 4),
            "iforest_cost_tuned": round(float(np.mean(iso_tuned_pred[mask] == 1)), 4),
        }

    # Attach scores & predictions to holdout DataFrame for triage queue generation
    scored_test_df = test_df.copy()
    scored_test_df["anomaly_score"] = np.round(iso_test_scores, 5)
    scored_test_df["flagged_static"] = static_test_pred
    scored_test_df["flagged_zscore"] = z_test_pred
    scored_test_df["flagged_iforest_tuned"] = iso_tuned_pred

    return {
        "split_summary": {
            "train_user_days": len(train_df),
            "val_user_days": len(val_df),
            "val_incidents": int(y_val.sum()),
            "test_user_days": len(test_df),
            "test_incidents": int(y_test.sum()),
        },
        "cost_matrix": {
            "false_positive_eur": cm.false_positive_eur,
            "false_negative_eur": cm.false_negative_eur,
        },
        "models": {
            "static_siem_rules": static_metrics,
            "rolling_zscore": z_metrics,
            "iforest_default": iso_default_metrics,
            "iforest_cost_tuned": iso_tuned_metrics,
        },
        "attack_recall": attack_recall,
        "cost_curve": cost_curve_df,
        "scored_test_df": scored_test_df,
    }
