"""M4 Dual-Path Escalation Engine: Top-K Score Cascading vs. Structural & Hybrid Gating.

Calibrates log-odds fusion weights and escalation cutoffs strictly on the chronological
validation split, then evaluates PR-AUC, Minority F1, Recall @ 1%/0.5% FPR, 9-bucket
typology recall, escalation capture rates, and Detection-vs-Latency Pareto curves on test.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS
from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    compute_typology_recall,
    find_best_f1_threshold,
    find_threshold_at_fpr,
)
from aml_dual_path.utils.provenance import collect_hardware_info

_EPS = 1e-7


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def blend_log_odds(m1_scores: np.ndarray, m3_scores: np.ndarray, alpha: float) -> np.ndarray:
    """Convex log-odds fusion: sigmoid((1 - alpha) * logit(m1) + alpha * logit(m3))."""
    return _sigmoid((1.0 - alpha) * _safe_logit(m1_scores) + alpha * _safe_logit(m3_scores))


def fit_log_odds_fusion_alpha(
    y_val: np.ndarray,
    m1_val: np.ndarray,
    m3_val: np.ndarray,
) -> float:
    """Select optimal M3 log-odds weight alpha strictly on validation PR-AUC."""
    l1 = _safe_logit(m1_val)
    l3 = _safe_logit(m3_val)
    best_alpha = 0.5
    best_ap = -1.0
    for alpha in np.linspace(0.05, 0.95, 19):
        probs = _sigmoid((1.0 - alpha) * l1 + alpha * l3)
        ap = float(average_precision_score(y_val, probs))
        if ap > best_ap:
            best_ap = ap
            best_alpha = float(round(alpha, 4))
    return best_alpha


def compute_structural_trigger_scores(struct_feats: dict[str, np.ndarray]) -> np.ndarray:
    """Compute a pure structural/graph-burst escalation priority score (zero M1 score dependency).

    Combines strictly causal 1-hop structural signals:
      - New cross-bank counterparty link (from_bank != to_bank & pair_tx_cnt_7d == 0)
      - 24h fan-out / fan-in unique-counterparty burst
      - 24h pass-through layering (prior inflow followed by proportional outflow)
      - 7d reciprocal pair transfer indicator
    """
    same_bank = np.asarray(struct_feats["same_bank"], dtype=np.float64)
    pair_7d = np.asarray(struct_feats["pair_tx_cnt_7d"], dtype=np.float64)
    out_uniq_24h = np.asarray(struct_feats["sender_out_uniq_dst_24h"], dtype=np.float64)
    in_uniq_24h = np.asarray(struct_feats["receiver_in_uniq_src_24h"], dtype=np.float64)
    sender_in_24h = np.asarray(struct_feats["sender_in_tx_cnt_24h"], dtype=np.float64)
    in_out_ratio = np.clip(
        np.asarray(struct_feats["sender_in_out_amt_ratio_24h"], dtype=np.float64), 0.0, 2.0
    )
    has_recip = np.asarray(struct_feats["has_recip_7d"], dtype=np.float64)

    new_cross_bank = (1.0 - same_bank) * (pair_7d == 0.0).astype(np.float64)
    degree_burst = np.log1p(np.maximum(out_uniq_24h, 0.0)) + np.log1p(np.maximum(in_uniq_24h, 0.0))
    passthrough = np.log1p(np.maximum(sender_in_24h, 0.0)) * in_out_ratio

    return 1.5 * new_cross_bank + 1.0 * degree_burst + 1.5 * passthrough + 2.0 * has_recip


def _eval_single_policy(
    policy_name: str,
    policy_family: str,
    target_budget: float,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    test_buckets: np.ndarray,
    test_escalated_mask: np.ndarray,
    fast_latency_p95_ms: float,
    deep_latency_p95_ms: float,
) -> dict:
    f1_t = find_best_f1_threshold(y_val, val_scores)
    fpr1_t = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
    fpr05_t = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.005)

    val_metrics = compute_aml_metrics(y_val, val_scores, f1_t, fpr1_t, fpr05_t)
    test_metrics = compute_aml_metrics(y_test, test_scores, f1_t, fpr1_t, fpr05_t)
    typ_f1 = compute_typology_recall(y_test, test_scores, test_buckets, f1_t)
    typ_1pct = compute_typology_recall(y_test, test_scores, test_buckets, fpr1_t)

    esc_rate = float(np.mean(test_escalated_mask))
    illicit_mask = y_test == 1
    total_illicit = int(np.sum(illicit_mask))
    esc_capture_overall = (
        float(np.sum(illicit_mask & test_escalated_mask) / total_illicit)
        if total_illicit > 0
        else 0.0
    )

    capture_by_bucket: dict[str, float] = {}
    for b in NINE_LAUNDERING_BUCKETS:
        b_mask = illicit_mask & (test_buckets == b)
        b_tot = int(np.sum(b_mask))
        capture_by_bucket[b] = (
            float(np.sum(b_mask & test_escalated_mask) / b_tot) if b_tot > 0 else 0.0
        )

    eff_mean_latency_ms = fast_latency_p95_ms + esc_rate * deep_latency_p95_ms
    # If executed synchronously, p95 hits deep_latency whenever escalation_rate >= 5%
    sync_e2e_p95_ms = (
        fast_latency_p95_ms + deep_latency_p95_ms if esc_rate >= 0.05 else fast_latency_p95_ms
    )

    return {
        "policy_name": policy_name,
        "policy_family": policy_family,
        "target_budget": float(target_budget),
        "actual_escalation_rate": round(esc_rate, 6),
        "escalation_capture_overall": round(esc_capture_overall, 4),
        "escalation_capture_by_bucket": {k: round(v, 4) for k, v in capture_by_bucket.items()},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_typology_recall_at_f1": typ_f1,
        "test_typology_recall_at_1pct_fpr": typ_1pct,
        "latency_profile": {
            "sync_fast_path_p95_ms": round(float(fast_latency_p95_ms), 3),
            "effective_mean_compute_ms": round(float(eff_mean_latency_ms), 3),
            "if_synchronous_e2e_p95_ms": round(float(sync_e2e_p95_ms), 3),
            "deep_path_compute_reduction_vs_full": round(1.0 - esc_rate, 4),
        },
    }


def evaluate_m4_escalation_frontier(
    y_val: np.ndarray,
    m1_val: np.ndarray,
    m3_val: np.ndarray,
    struct_val: dict[str, np.ndarray],
    y_test: np.ndarray,
    m1_test: np.ndarray,
    m3_test: np.ndarray,
    struct_test: dict[str, np.ndarray],
    test_buckets: np.ndarray,
    k_budgets: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20),
    fast_latency_p95_ms: float = 0.186,
    deep_latency_p95_ms: float = 4.685,
    delta_t_label: str = "1h",
    seed: int = 42,
) -> dict:
    """Benchmark M1-only, M3-only, Top-K cascading, Structural gating, Hybrid gating, and Full Fusion."""
    y_val = np.asarray(y_val, dtype=np.int8)
    y_test = np.asarray(y_test, dtype=np.int8)
    m1_val = np.asarray(m1_val, dtype=np.float64)
    m3_val = np.asarray(m3_val, dtype=np.float64)
    m1_test = np.asarray(m1_test, dtype=np.float64)
    m3_test = np.asarray(m3_test, dtype=np.float64)
    test_buckets = np.asarray(test_buckets)

    alpha = fit_log_odds_fusion_alpha(y_val, m1_val, m3_val)
    fused_val_all = blend_log_odds(m1_val, m3_val, alpha)
    fused_test_all = blend_log_odds(m1_test, m3_test, alpha)

    s_val = compute_structural_trigger_scores(struct_val)
    s_test = compute_structural_trigger_scores(struct_test)

    policies: list[dict] = []

    # 0. Reference endpoints: M1-only (0% escalation), M3-only (100% deep), Full M1+M3 Fusion (100% async sweep)
    policies.append(
        _eval_single_policy(
            "M1_only",
            "baseline_fast",
            0.0,
            y_val,
            m1_val,
            y_test,
            m1_test,
            test_buckets,
            np.zeros(len(y_test), dtype=bool),
            fast_latency_p95_ms,
            deep_latency_p95_ms,
        )
    )
    policies.append(
        _eval_single_policy(
            f"M3_only_dt{delta_t_label}",
            "baseline_deep",
            1.0,
            y_val,
            m3_val,
            y_test,
            m3_test,
            test_buckets,
            np.ones(len(y_test), dtype=bool),
            0.0,
            deep_latency_p95_ms,
        )
    )
    policies.append(
        _eval_single_policy(
            "M4_full_fusion_100pct",
            "micro_batch_full_sweep",
            1.0,
            y_val,
            fused_val_all,
            y_test,
            fused_test_all,
            test_buckets,
            np.ones(len(y_test), dtype=bool),
            fast_latency_p95_ms,
            deep_latency_p95_ms,
        )
    )

    # Budgeted policies across K ∈ {1%, 5%, 10%, 20%}
    for k in k_budgets:
        pct_tag = f"{int(round(k * 100))}pct"

        # A. Top-K Score Cascading (thresholds strictly calibrated on validation!)
        tau_m1 = float(np.quantile(m1_val, 1.0 - k))
        mask_val_tk = m1_val >= tau_m1
        mask_test_tk = m1_test >= tau_m1
        policies.append(
            _eval_single_policy(
                f"M4_topk_{pct_tag}",
                "top_k_score",
                k,
                y_val,
                np.where(mask_val_tk, fused_val_all, m1_val),
                y_test,
                np.where(mask_test_tk, fused_test_all, m1_test),
                test_buckets,
                mask_test_tk,
                fast_latency_p95_ms,
                deep_latency_p95_ms,
            )
        )

        # B. Pure Structural Gating (matched compute budget K, zero M1 score used for routing)
        tau_struct = float(np.quantile(s_val, 1.0 - k))
        mask_val_st = s_val >= tau_struct
        mask_test_st = s_test >= tau_struct
        policies.append(
            _eval_single_policy(
                f"M4_structural_{pct_tag}",
                "structural_gating",
                k,
                y_val,
                np.where(mask_val_st, fused_val_all, m1_val),
                y_test,
                np.where(mask_test_st, fused_test_all, m1_test),
                test_buckets,
                mask_test_st,
                fast_latency_p95_ms,
                deep_latency_p95_ms,
            )
        )

        # C. Hybrid Gating: union of top-(K/2) M1 score and top-(K/2) structural priority
        half_k = k * 0.5
        tau_m1_h = float(np.quantile(m1_val, 1.0 - half_k))
        tau_st_h = float(np.quantile(s_val, 1.0 - half_k))
        mask_val_hy = (m1_val >= tau_m1_h) | (s_val >= tau_st_h)
        mask_test_hy = (m1_test >= tau_m1_h) | (s_test >= tau_st_h)
        policies.append(
            _eval_single_policy(
                f"M4_hybrid_{pct_tag}",
                "hybrid_score_plus_structural",
                k,
                y_val,
                np.where(mask_val_hy, fused_val_all, m1_val),
                y_test,
                np.where(mask_test_hy, fused_test_all, m1_test),
                test_buckets,
                mask_test_hy,
                fast_latency_p95_ms,
                deep_latency_p95_ms,
            )
        )

    # D. Explicit Boolean Structural Rule Trigger (new cross-bank + (degree burst or passthrough/recip))
    def _rule_mask(sf: dict[str, np.ndarray]) -> np.ndarray:
        new_xbank = (np.asarray(sf["same_bank"]) == 0) & (np.asarray(sf["pair_tx_cnt_7d"]) == 0)
        burst = (np.asarray(sf["sender_out_uniq_dst_24h"]) >= 3) | (
            np.asarray(sf["receiver_in_uniq_src_24h"]) >= 3
        )
        pt_or_rec = (
            (np.asarray(sf["sender_in_tx_cnt_24h"]) >= 1)
            & (np.asarray(sf["sender_in_out_amt_ratio_24h"]) >= 0.5)
        ) | (np.asarray(sf["has_recip_7d"]) >= 1)
        return new_xbank & (burst | pt_or_rec)

    mask_val_rule = _rule_mask(struct_val)
    mask_test_rule = _rule_mask(struct_test)
    policies.append(
        _eval_single_policy(
            "M4_structural_rule_trigger",
            "structural_rule_trigger",
            float(np.mean(mask_val_rule)),
            y_val,
            np.where(mask_val_rule, fused_val_all, m1_val),
            y_test,
            np.where(mask_test_rule, fused_test_all, m1_test),
            test_buckets,
            mask_test_rule,
            fast_latency_p95_ms,
            deep_latency_p95_ms,
        )
    )

    return {
        "model_name": f"M4-Escalation-Frontier-dt{delta_t_label}",
        "delta_t_label": delta_t_label,
        "seed": int(seed),
        "val_calibrated_alpha_m3": alpha,
        "hardware": collect_hardware_info(device="cpu"),
        "policies": policies,
    }
