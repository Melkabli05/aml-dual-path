import numpy as np

from aml_dual_path.models.m4_escalation import (
    compute_structural_trigger_scores,
    evaluate_m4_escalation_frontier,
    fit_log_odds_fusion_alpha,
)


def test_m4_escalation_frontier_improves_over_m1_and_reconciles_9_buckets():
    rng = np.random.default_rng(42)
    n_val, n_test = 2000, 2000

    def make_scores(n: int):
        y = np.zeros(n, dtype=np.int8)
        buckets = np.array(["BENIGN"] * n, dtype=object)
        # 20 FAN-IN (M1 strong) + 20 CYCLE (M1 blind, M3 strong, high structural burst!)
        y[:20] = 1
        buckets[:20] = "FAN-IN"
        y[20:40] = 1
        buckets[20:40] = "CYCLE"

        m1 = rng.uniform(0.001, 0.05, size=n)
        m3 = rng.uniform(0.001, 0.05, size=n)
        m1[:20] = rng.uniform(0.6, 0.95, size=20)
        m3[:20] = rng.uniform(0.4, 0.85, size=20)
        # M1 misses CYCLE (scores look benign), M3 catches CYCLE strongly!
        m1[20:40] = rng.uniform(0.01, 0.06, size=20)
        m3[20:40] = rng.uniform(0.75, 0.98, size=20)

        struct_feats = {
            "same_bank": np.ones(n, dtype=np.float32),
            "pair_tx_cnt_7d": np.ones(n, dtype=np.float32),
            "sender_out_uniq_dst_24h": rng.integers(0, 2, size=n).astype(np.float32),
            "receiver_in_uniq_src_24h": rng.integers(0, 2, size=n).astype(np.float32),
            "sender_in_tx_cnt_24h": np.zeros(n, dtype=np.float32),
            "sender_in_out_amt_ratio_24h": np.zeros(n, dtype=np.float32),
            "has_recip_7d": np.zeros(n, dtype=np.float32),
        }
        # Inject strong structural signals (cross-bank new + passthrough + burst) on CYCLE edges
        struct_feats["same_bank"][20:40] = 0.0
        struct_feats["pair_tx_cnt_7d"][20:40] = 0.0
        struct_feats["sender_in_tx_cnt_24h"][20:40] = 3.0
        struct_feats["sender_in_out_amt_ratio_24h"][20:40] = 0.9
        struct_feats["sender_out_uniq_dst_24h"][20:40] = 4.0
        return y, buckets, m1, m3, struct_feats

    y_val, _, m1_val, m3_val, sf_val = make_scores(n_val)
    y_test, b_test, m1_test, m3_test, sf_test = make_scores(n_test)

    alpha = fit_log_odds_fusion_alpha(y_val, m1_val, m3_val)
    assert 0.0 < alpha < 1.0

    s_score_val = compute_structural_trigger_scores(sf_val)
    assert s_score_val[20:40].mean() > s_score_val[40:].mean()

    report = evaluate_m4_escalation_frontier(
        y_val=y_val,
        m1_val=m1_val,
        m3_val=m3_val,
        struct_val=sf_val,
        y_test=y_test,
        m1_test=m1_test,
        m3_test=m3_test,
        struct_test=sf_test,
        test_buckets=b_test,
        k_budgets=(0.05, 0.10),
        fast_latency_p95_ms=0.2,
        deep_latency_p95_ms=5.0,
    )

    policies = {p["policy_name"]: p for p in report["policies"]}
    assert "M1_only" in policies
    assert "M4_full_fusion_100pct" in policies
    assert "M4_topk_5pct" in policies
    assert "M4_structural_5pct" in policies
    assert "M4_hybrid_5pct" in policies

    # Full fusion and hybrid gating must beat M1 alone because M1 drops CYCLE!
    assert (
        policies["M4_full_fusion_100pct"]["test_metrics"]["pr_auc"]
        > policies["M1_only"]["test_metrics"]["pr_auc"]
    )
    assert (
        policies["M4_hybrid_5pct"]["escalation_capture_by_bucket"]["CYCLE"]
        > policies["M4_topk_5pct"]["escalation_capture_by_bucket"]["CYCLE"]
    )

    # Strict 9-bucket reconciliation check
    for p in report["policies"]:
        assert sum(v["total"] for v in p["test_typology_recall_at_f1"].values()) == int(
            y_test.sum()
        )
