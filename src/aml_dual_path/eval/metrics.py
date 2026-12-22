"""Imbalance-aware AML evaluation metrics and 9-bucket typology recall breakdown."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS


def find_threshold_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> float:
    """Find the lowest score threshold achieving empirical FPR <= target_fpr."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    neg_scores = y_score[y_true == 0]
    if neg_scores.size == 0:
        return 0.5
    # Using quantile of negative scores: fraction of negatives strictly >= threshold <= target_fpr
    q = max(0.0, min(1.0, 1.0 - target_fpr))
    return float(np.quantile(neg_scores, q, method="higher"))


def find_best_f1_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """Find the score threshold maximizing minority-class F1 on a calibration split."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        return 0.5
    # precision and recall have length len(thresholds) + 1
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def _recall_and_fpr_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float]:
    preds = y_score >= threshold
    tp = int(np.sum(preds & (y_true == 1)))
    fp = int(np.sum(preds & (y_true == 0)))
    fn = int(np.sum((~preds) & (y_true == 1)))
    tn = int(np.sum((~preds) & (y_true == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return precision, recall, f1, fpr


def _exact_roc_recall_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    if valid.size == 0:
        return 0.0
    return float(tpr[valid[-1]])


def compute_aml_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    f1_threshold: float,
    fpr_1pct_threshold: float,
    fpr_05pct_threshold: float,
) -> dict[str, float]:
    """Compute imbalance-aware AML evaluation metrics using calibrated thresholds + oracle ROC points."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)

    pr_auc = float(average_precision_score(y_true, y_score)) if np.any(y_true == 1) else 0.0

    prec_f1, rec_f1, f1_val, fpr_f1 = _recall_and_fpr_at_threshold(y_true, y_score, f1_threshold)
    _, rec_1pct, _, actual_fpr_1pct = _recall_and_fpr_at_threshold(
        y_true, y_score, fpr_1pct_threshold
    )
    _, rec_05pct, _, actual_fpr_05pct = _recall_and_fpr_at_threshold(
        y_true, y_score, fpr_05pct_threshold
    )

    return {
        "pr_auc": pr_auc,
        "minority_f1": float(f1_val),
        "precision_at_f1_thresh": float(prec_f1),
        "recall_at_f1_thresh": float(rec_f1),
        "fpr_at_f1_thresh": float(fpr_f1),
        "recall_at_1pct_fpr": float(rec_1pct),
        "actual_fpr_at_1pct_thresh": float(actual_fpr_1pct),
        "recall_at_05pct_fpr": float(rec_05pct),
        "actual_fpr_at_05pct_thresh": float(actual_fpr_05pct),
        "oracle_test_recall_at_1pct_fpr": _exact_roc_recall_at_fpr(y_true, y_score, 0.01),
        "oracle_test_recall_at_05pct_fpr": _exact_roc_recall_at_fpr(y_true, y_score, 0.005),
        "f1_threshold": float(f1_threshold),
        "fpr_1pct_threshold": float(fpr_1pct_threshold),
        "fpr_05pct_threshold": float(fpr_05pct_threshold),
    }


def compute_typology_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    pattern_buckets: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float | int]]:
    """Compute recall per laundering typology across all 9 buckets, verifying total reconciliation."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    pattern_buckets = np.asarray(pattern_buckets)
    preds = y_score >= threshold

    illicit_mask = y_true == 1
    total_illicit = int(np.sum(illicit_mask))
    total_detected = int(np.sum(illicit_mask & preds))

    out: dict[str, dict[str, float | int]] = {}
    sum_total = 0
    sum_detected = 0

    for bucket in NINE_LAUNDERING_BUCKETS:
        b_mask = illicit_mask & (pattern_buckets == bucket)
        b_total = int(np.sum(b_mask))
        b_detected = int(np.sum(b_mask & preds))
        sum_total += b_total
        sum_detected += b_detected
        out[bucket] = {
            "total": b_total,
            "detected": b_detected,
            "recall": float(b_detected / b_total) if b_total > 0 else 0.0,
        }

    if sum_total != total_illicit or sum_detected != total_detected:
        raise ValueError(
            f"Typology recall reconciliation failed: buckets=({sum_detected}/{sum_total}) "
            f"vs overall=({total_detected}/{total_illicit})"
        )

    return out
