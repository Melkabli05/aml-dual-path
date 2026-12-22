import numpy as np
import polars as pl
import pytest

from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    compute_typology_recall,
    find_best_f1_threshold,
    find_threshold_at_fpr,
)
from aml_dual_path.models.m0_baseline import (
    M0_FEATURES,
    M0_NO_FORMAT_FEATURES,
    train_and_evaluate_m0,
)


def test_metrics_and_typology_recall_reconcile():
    y_true = np.array([0] * 196 + [1, 1, 1, 1])
    # High scores for 3 positives and 1 negative
    y_score = np.concatenate(
        [
            np.linspace(0.01, 0.20, 195),
            np.array([0.85]),  # 1 false positive at high score
            np.array([0.95, 0.90, 0.80, 0.10]),  # 3 caught, 1 missed at high threshold
        ]
    )
    buckets = np.array(["BENIGN"] * 196 + ["CYCLE", "FAN-OUT", "FAN-OUT", "UNASSIGNED"])

    thresh_1pct = find_threshold_at_fpr(y_true, y_score, target_fpr=0.01)
    best_f1_thresh = find_best_f1_threshold(y_true, y_score)

    metrics = compute_aml_metrics(
        y_true=y_true,
        y_score=y_score,
        f1_threshold=best_f1_thresh,
        fpr_1pct_threshold=thresh_1pct,
        fpr_05pct_threshold=find_threshold_at_fpr(y_true, y_score, target_fpr=0.005),
    )

    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["pr_auc"] == pytest.approx(0.696759, abs=1e-4)
    assert metrics["recall_at_1pct_fpr"] == pytest.approx(0.75)

    typology = compute_typology_recall(y_true, y_score, buckets, threshold=thresh_1pct)
    assert len(typology) == 9
    assert typology["CYCLE"]["total"] == 1
    assert typology["CYCLE"]["detected"] == 1
    assert typology["FAN-OUT"]["total"] == 2
    assert typology["FAN-OUT"]["detected"] == 2
    assert typology["UNASSIGNED"]["total"] == 1
    assert typology["UNASSIGNED"]["detected"] == 0
    # Strict reconciliation: sum across 9 buckets == overall detected / total
    assert sum(v["total"] for v in typology.values()) == int(y_true.sum())
    assert sum(v["detected"] for v in typology.values()) == 3


def test_m0_and_m0_no_format_feature_sets_and_pipeline():
    assert "payment_format" in M0_FEATURES
    assert "payment_format" not in M0_NO_FORMAT_FEATURES

    rng = np.random.default_rng(42)

    def make_split(n: int, start_epoch: int) -> pl.DataFrame:
        is_illicit = (rng.random(n) < 0.05).astype(np.int8)
        payment_format = np.where(
            is_illicit == 1, "ACH", rng.choice(["Cheque", "Credit Card", "Cash"], size=n)
        )
        amount = np.where(
            is_illicit == 1, rng.uniform(5000, 20000, size=n), rng.uniform(10, 500, size=n)
        )
        buckets = np.where(
            is_illicit == 1, rng.choice(["CYCLE", "FAN-OUT", "UNASSIGNED"], size=n), "BENIGN"
        )
        return pl.DataFrame(
            {
                "timestamp_epoch": np.arange(start_epoch, start_epoch + n * 60, 60, dtype=np.int64),
                "from_bank": rng.choice(["001", "010", "012"], size=n),
                "from_account": [f"A{i % 50}" for i in range(n)],
                "to_bank": rng.choice(["001", "010", "012"], size=n),
                "to_account": [f"B{i % 50}" for i in range(n)],
                "amount_received": amount,
                "receiving_currency": rng.choice(["US Dollar", "Euro"], size=n),
                "amount_paid": amount,
                "payment_currency": rng.choice(["US Dollar", "Euro"], size=n),
                "payment_format": payment_format,
                "is_laundering": is_illicit,
                "pattern_bucket": buckets,
            }
        )

    train_df = make_split(400, 1_662_000_000)
    val_df = make_split(150, 1_662_100_000)
    test_df = make_split(150, 1_662_200_000)

    res_m0 = train_and_evaluate_m0(
        train_df, val_df, test_df, include_payment_format=True, num_boost_round=20
    )
    res_no_fmt = train_and_evaluate_m0(
        train_df, val_df, test_df, include_payment_format=False, num_boost_round=20
    )

    assert res_m0["model_name"] == "M0"
    assert res_no_fmt["model_name"] == "M0-NoFormat"
    assert "payment_format" in res_m0["features"]
    assert "payment_format" not in res_no_fmt["features"]
    assert res_m0["test_metrics"]["pr_auc"] > 0.8
    assert res_no_fmt["test_metrics"]["pr_auc"] > 0.8
    assert len(res_m0["test_typology_recall_at_f1"]) == 9


def test_m0_does_not_saturate_under_extreme_imbalance():
    rng = np.random.default_rng(7)

    def make_imbalanced_split(n: int, start_epoch: int) -> pl.DataFrame:
        # ~0.3% positive rate mimicking real AML class imbalance
        is_illicit = (rng.random(n) < 0.003).astype(np.int8)
        payment_format = np.where(
            is_illicit == 1,
            rng.choice(["ACH", "Cheque"], p=[0.85, 0.15], size=n),
            rng.choice(
                ["ACH", "Cheque", "Credit Card", "Cash"], p=[0.12, 0.38, 0.30, 0.20], size=n
            ),
        )
        amount = np.where(
            is_illicit == 1,
            rng.lognormal(mean=9.0, sigma=1.2, size=n),
            rng.lognormal(mean=6.0, sigma=1.5, size=n),
        )
        buckets = np.where(is_illicit == 1, rng.choice(["CYCLE", "UNASSIGNED"], size=n), "BENIGN")
        return pl.DataFrame(
            {
                "timestamp_epoch": np.arange(start_epoch, start_epoch + n * 60, 60, dtype=np.int64),
                "from_bank": rng.choice(["001", "010", "012"], size=n),
                "from_account": [f"A{i % 200}" for i in range(n)],
                "to_bank": rng.choice(["001", "010", "012"], size=n),
                "to_account": [f"B{i % 200}" for i in range(n)],
                "amount_received": amount,
                "receiving_currency": rng.choice(["US Dollar", "Euro"], size=n),
                "amount_paid": amount,
                "payment_currency": rng.choice(["US Dollar", "Euro"], size=n),
                "payment_format": payment_format,
                "is_laundering": is_illicit,
                "pattern_bucket": buckets,
            }
        )

    train_df = make_imbalanced_split(6000, 1_662_000_000)
    val_df = make_imbalanced_split(2000, 1_662_500_000)
    test_df = make_imbalanced_split(2000, 1_662_900_000)

    res = train_and_evaluate_m0(
        train_df, val_df, test_df, include_payment_format=True, num_boost_round=50
    )
    assert res["best_iteration"] >= 5
    assert res["val_metrics"]["f1_threshold"] < 0.99
    assert res["val_metrics"]["fpr_1pct_threshold"] < 0.99
