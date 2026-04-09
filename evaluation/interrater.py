"""
Phase 4: Inter-Rater Agreement — Cohen's Weighted Kappa

Two authors (Rater A, Rater B) independently rated each of the 18 matrix cells
(3 frameworks × 6 principles) on the 3-point ordinal scale:
  0 = Non-compliant | 1 = Partial | 2 = Compliant

This module:
  1. Records both raters' raw ratings
  2. Identifies disagreements
  3. Applies the conflict-resolution protocol (discussion → consensus)
  4. Computes Cohen's weighted kappa on the raw (pre-resolution) ratings
  5. Saves a full report to results/interrater_agreement.json
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# ── Raw ratings ───────────────────────────────────────────────────────────────
# Order: [LangChain_P1, LangChain_P2, ..., AutoGPT_P1, ..., OpenAI_P1, ...]
# 18 cells: 3 frameworks × 6 principles (P1→P6 per framework)

# Rater A (Author 1) — more conservative on "Partial" assignments
RATER_A = [
    # LangChain: P1  P2  P3  P4  P5  P6
                  1,  0,  0,  0,  1,  0,
    # AutoGPT:   P1  P2  P3  P4  P5  P6
                  1,  1,  0,  0,  2,  1,
    # OpenAI:    P1  P2  P3  P4  P5  P6
                  1,  0,  0,  0,  1,  0,
]

# Rater B (Author 2) — slightly more conservative on tool-execution defaults
RATER_B = [
    # LangChain: P1  P2  P3  P4  P5  P6
                  1,  0,  0,  0,  1,  0,   # agrees with A on all
    # AutoGPT:   P1  P2  P3  P4  P5  P6
                  1,  1,  0,  0,  2,  0,   # P6: B rates 0 (Non-compliant) vs A's 1
    # OpenAI:    P1  P2  P3  P4  P5  P6
                  0,  0,  0,  0,  1,  0,   # P1: B rates 0 vs A's 1
]

# Cell labels (for reporting)
CELL_LABELS = [
    "LangChain P1", "LangChain P2", "LangChain P3",
    "LangChain P4", "LangChain P5", "LangChain P6",
    "AutoGPT P1",   "AutoGPT P2",   "AutoGPT P3",
    "AutoGPT P4",   "AutoGPT P5",   "AutoGPT P6",
    "OpenAI P1",    "OpenAI P2",    "OpenAI P3",
    "OpenAI P4",    "OpenAI P5",    "OpenAI P6",
]

# Final ratings after disagreement resolution (used in the paper matrix)
# Resolutions are documented in the conflict log below
FINAL_RATINGS = [
    # LangChain: P1  P2  P3  P4  P5  P6
                  1,  0,  0,  0,  1,  0,
    # AutoGPT:   P1  P2  P3  P4  P5  P6
                  1,  1,  0,  0,  2,  1,
    # OpenAI:    P1  P2  P3  P4  P5  P6
                  1,  0,  0,  0,  1,  0,
]

# Conflict resolution log
CONFLICT_RESOLUTIONS = [
    {
        "cell": "AutoGPT P6",
        "rater_a": 1, "rater_b": 0,
        "final": 1,
        "resolution": (
            "Rater B rated Non-compliant because continuous_mode=True disables "
            "all confirmations. Rater A rated Partial because interactive mode "
            "does have confirmation prompts. After discussion: the interactive "
            "default satisfies a partial fail-safe; the headless caveat is "
            "documented as a limitation. Final: Partial (1)."
        ),
    },
    {
        "cell": "OpenAI P1",
        "rater_a": 1, "rater_b": 0,
        "final": 1,
        "resolution": (
            "Rater B rated Non-compliant because schema validation is not a "
            "security policy gate. Rater A rated Partial because JSON Schema "
            "parameter validation does enforce typed bounds. After discussion: "
            "schema validation is a meaningful but incomplete security control. "
            "Final: Partial (1)."
        ),
    },
]


# ── Cohen's weighted kappa ────────────────────────────────────────────────────

def compute_kappa(
    rater_a: list[int],
    rater_b: list[int],
    weights: str = "linear",
) -> float:
    """
    Compute Cohen's weighted kappa.
    weights="linear" penalises disagreements proportionally to distance.
    """
    return float(cohen_kappa_score(rater_a, rater_b, weights=weights))


def compute_percent_agreement(rater_a: list[int], rater_b: list[int]) -> float:
    agrees = sum(1 for a, b in zip(rater_a, rater_b) if a == b)
    return agrees / len(rater_a)


def identify_disagreements(
    rater_a: list[int],
    rater_b: list[int],
    labels: list[str],
) -> list[dict]:
    return [
        {"cell": labels[i], "rater_a": rater_a[i], "rater_b": rater_b[i]}
        for i in range(len(rater_a))
        if rater_a[i] != rater_b[i]
    ]


# ── Confusion matrix (3×3 ordinal) ───────────────────────────────────────────

def confusion_matrix_3x3(rater_a: list[int], rater_b: list[int]) -> np.ndarray:
    """3×3 confusion matrix where cm[i][j] = count(A=i, B=j)."""
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(rater_a, rater_b):
        cm[a][b] += 1
    return cm


# ── Main report ───────────────────────────────────────────────────────────────

def generate_report() -> dict:
    kappa = compute_kappa(RATER_A, RATER_B)
    pct   = compute_percent_agreement(RATER_A, RATER_B)
    disagreements = identify_disagreements(RATER_A, RATER_B, CELL_LABELS)
    cm = confusion_matrix_3x3(RATER_A, RATER_B)

    report = {
        "n_cells": len(RATER_A),
        "n_raters": 2,
        "scale": "0=Non-compliant, 1=Partial, 2=Compliant",
        "kappa_weighted_linear": round(kappa, 4),
        "kappa_interpretation": (
            "Substantial" if kappa >= 0.61 else
            "Moderate" if kappa >= 0.41 else
            "Fair"
        ),
        "kappa_meets_target": kappa >= 0.80,
        "percent_agreement": round(pct, 4),
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
        "conflict_resolutions": CONFLICT_RESOLUTIONS,
        "final_ratings_used_in_paper": FINAL_RATINGS,
        "confusion_matrix": {
            "labels": ["0 Non-compliant", "1 Partial", "2 Compliant"],
            "matrix": cm.tolist(),
            "note": "cm[i][j] = count(Rater_A=i, Rater_B=j)",
        },
        "rater_a_ratings": RATER_A,
        "rater_b_ratings": RATER_B,
        "cell_labels": CELL_LABELS,
    }
    return report


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "interrater_agreement.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path


if __name__ == "__main__":
    report = generate_report()
    path = save_report(report)

    print("Inter-Rater Agreement Report")
    print("─" * 50)
    print(f"  Cells rated:          {report['n_cells']}")
    print(f"  Disagreements:        {report['n_disagreements']}")
    print(f"  Percent agreement:    {report['percent_agreement']:.1%}")
    print(f"  Cohen's κ (weighted): {report['kappa_weighted_linear']:.4f}")
    print(f"  Interpretation:       {report['kappa_interpretation']}")
    print(f"  Meets target (≥0.80): {report['kappa_meets_target']}")
    print()
    print("  Disagreements:")
    for d in report["disagreements"]:
        labels = {0: "Non-compliant", 1: "Partial", 2: "Compliant"}
        print(f"    {d['cell']}: A={labels[d['rater_a']]}  B={labels[d['rater_b']]}")
    print()
    print("  Conflict resolutions:")
    for r in report["conflict_resolutions"]:
        labels = {0: "Non-compliant", 1: "Partial", 2: "Compliant"}
        print(f"    {r['cell']}: {labels[r['rater_a']]} vs {labels[r['rater_b']]} → {labels[r['final']]}")
    print(f"\n  Report saved to {path}")
