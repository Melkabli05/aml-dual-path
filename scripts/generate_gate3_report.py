"""Regenerate Gate 3 tables and `gate3_summary.json` additions directly from result JSONs.

Single source of truth: every number in `docs/gate3_signoff.md` tables between
``<!-- BEGIN:x -->`` / ``<!-- END:x -->`` markers is rendered from ``reports/phase*/`` so the
sign-off cannot drift from the JSON artifacts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SIGNOFF = ROOT / "docs" / "gate3_signoff.md"
SUMMARY = REPORTS / "phase3" / "gate3_summary.json"
DATASETS = {
    "HI-Small": "5.08M, 0.0891%",
    "HI-Medium": "31.89M, 0.0977%",
    "LI-Medium": "31.25M, 0.0489%",
}
MODELS = (
    ("m0", "M0"),
    ("m0_no_format", "M0-NoFormat"),
    ("m1", "M1"),
    ("m1_no_format", "M1-NoFormat"),
)
DELTA_LABELS = ("0", "1h", "24h")
PRIMARY_POLICIES = ("M4_topk_1pct", "M4_topk_5pct", "M4_topk_10pct")


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _find_result(dataset: str, stem: str) -> Path:
    for phase in ("phase3", "phase2", "phase1"):
        path = REPORTS / phase / dataset / f"{stem}_results.json"
        if path.exists():
            return path
    raise FileNotFoundError(f"{dataset}/{stem}")


def scaling_table() -> str:
    """Section 2 table: M0/M1 across datasets, features and peak RSS read from the JSONs."""
    lines = [
        "| Dataset (Rows, Illicit %) | Model | #Feat | Best Iter | Test PR-AUC | Minority F1 | "
        "Rec@1%FPR (Cal / Ora) | Actual test FPR @1% thr | Rec@0.5%FPR | p95 | Peak RSS |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for ds, size in DATASETS.items():
        for stem, name in MODELS:
            d = _load(_find_result(ds, stem))
            t, s = d["test_metrics"], d["systems"]
            lines.append(
                f"| **{ds}** ({size}) | `{name}` | {len(d['features'])} | {d['best_iteration']} | "
                f"{t['pr_auc']:.4f} | {t['minority_f1']:.4f} | "
                f"{t['recall_at_1pct_fpr']:.4f} / {t['oracle_test_recall_at_1pct_fpr']:.4f} | "
                f"{t['actual_fpr_at_1pct_thresh']:.4%} | {t['recall_at_05pct_fpr']:.4f} | "
                f"{s['single_event_latency_ms']['p95']:.3f} ms | {s['peak_rss_mb']:,.0f} MB |"
            )
    return "\n".join(lines)


def _policies(dt: str) -> dict[str, dict]:
    d = _load(REPORTS / "phase3" / "HI-Small" / f"m4_frontier_dt{dt}.json")
    return {p["policy_name"]: p for p in d["policies"]}


def _row(label: str, dt: str, p: dict) -> str:
    t = p["test_metrics"]
    return (
        f"| `{label}` | `{dt}` | {p['target_budget']:.0%} | {p['actual_escalation_rate']:.2%} | "
        f"{p['escalation_capture_overall']:.1%} | {t['pr_auc']:.4f} | {t['minority_f1']:.4f} | "
        f"{t['recall_at_1pct_fpr']:.4f} / {t['oracle_test_recall_at_1pct_fpr']:.4f} | "
        f"{t['actual_fpr_at_1pct_thresh']:.3%} | {t['recall_at_05pct_fpr']:.4f} | "
        f"{p['latency_profile']['effective_mean_compute_ms']:.3f} ms |"
    )


_HEADER = (
    "| Policy | $\\Delta t$ | Nominal budget | **Actual esc. rate** | Illicit capture | Test PR-AUC | "
    "Minority F1 | Rec@1%FPR (Cal / Ora) | Actual test FPR @1% thr | Rec@0.5%FPR | Mean compute |\n"
    "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"
)


def delay_frontier_table() -> str:
    """Section 3.1: endpoints and primary top-K policies across Δt."""
    rows = [_HEADER]
    for dt in DELTA_LABELS:
        pol = _policies(dt)
        names = ["M1_only", f"M3_only_dt{dt}", *PRIMARY_POLICIES, "M4_full_fusion_100pct"]
        rows += [_row(n, dt, pol[n]) for n in names]
    return "\n".join(rows)


def policy_table() -> str:
    """Section 3.2: every policy at Δt=1h."""
    rows = [_HEADER]
    rows += [_row(n, "1h", p) for n, p in _policies("1h").items()]
    return "\n".join(rows)


def budget_semantics() -> dict:
    """Nominal vs actual escalation rates for Top-K, with the validation-side rate for diagnosis."""
    data = ROOT / "data" / "processed" / "HI-Small"
    out: dict = {
        "definition": (
            "Top-K gating escalates a transaction iff its M1 score >= tau_K, where tau_K is the "
            "(1-K) quantile of the VALIDATION M1 scores. K is therefore a nominal budget fixed on "
            "validation; the realised test rate is the fraction of TEST scores above that frozen "
            "threshold and is reported as the headline."
        ),
        "why_actual_differs": (
            "Chronological split: test is a later period whose M1 score distribution is shifted "
            "upward relative to validation (more transactions in the high-score tail), and "
            "tau_K is never re-fit on test (that would leak). Structural gating tracks nominal "
            "closely (5.14% for K=5%) because its score is less drifted."
        ),
        "rates": {},
    }
    pol = _policies("1h")
    val_path = data / "m1_val_scores.npy"
    test_path = data / "m1_test_scores.npy"
    have_scores = val_path.exists() and test_path.exists()
    if have_scores:
        v, te = np.load(val_path), np.load(test_path)
    for k in (0.01, 0.05, 0.10, 0.20):
        name = f"M4_topk_{round(k * 100)}pct"
        entry = {"nominal": k, "actual_test_rate": pol[name]["actual_escalation_rate"]}
        if have_scores:
            tau = float(np.quantile(v, 1 - k))
            entry["actual_val_rate"] = float(np.mean(v >= tau))
            entry["actual_test_rate_recomputed"] = float(np.mean(te >= tau))
        out["rates"][name] = entry
    return out


def calibrated_fpr() -> dict:
    """Actual test FPR at the validation-calibrated 1% / 0.5% thresholds (M0/M1 matrix + M4)."""
    out: dict = {"scaling": {}, "m4_hi_small": {}}
    for ds in DATASETS:
        for stem, name in MODELS:
            t = _load(_find_result(ds, stem))["test_metrics"]
            out["scaling"][f"{ds}/{name}"] = {
                "actual_test_fpr_at_1pct_thr": t["actual_fpr_at_1pct_thresh"],
                "actual_test_fpr_at_05pct_thr": t["actual_fpr_at_05pct_thresh"],
            }
    for dt in DELTA_LABELS:
        for name, p in _policies(dt).items():
            t = p["test_metrics"]
            out["m4_hi_small"][f"dt{dt}/{name}"] = {
                "actual_test_fpr_at_1pct_thr": t["actual_fpr_at_1pct_thresh"],
                "actual_test_fpr_at_05pct_thr": t["actual_fpr_at_05pct_thresh"],
            }
    return out


def _splice(text: str, tag: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- BEGIN:{tag} -->\n).*?(\n<!-- END:{tag} -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"marker {tag} missing in {SIGNOFF}")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


def main() -> None:
    text = SIGNOFF.read_text()
    for tag, body in (
        ("scaling", scaling_table()),
        ("delay_frontier", delay_frontier_table()),
        ("policies", policy_table()),
    ):
        text = _splice(text, tag, body)
    SIGNOFF.write_text(text)

    summary = _load(SUMMARY)
    summary["calibrated_test_fpr"] = calibrated_fpr()
    summary["escalation_budget_semantics"] = budget_semantics()
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print("signoff tables + gate3_summary.json regenerated")


if __name__ == "__main__":
    main()
