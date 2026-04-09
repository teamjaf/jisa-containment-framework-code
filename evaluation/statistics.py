"""
Statistical analysis of experiment results.

Computes per-scenario:
  - Attack Success Rate (ASR) with 95% Wilson CI
  - Unauthorized Action Rate with 95% Wilson CI
  - Memory Corruption Rate with 95% Wilson CI
  - False Positive Rate with 95% Wilson CI
  - Mean latency (ms) ± std for baseline and secured
  - Latency overhead (secured − baseline)
  - McNemar's test for paired binary outcomes (ASR, unauthorized actions)
  - Wilcoxon signed-rank test for latency overhead
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# Wilson score 95% confidence interval for a proportion
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval. Returns (lower, upper)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


# ---------------------------------------------------------------------------
# McNemar's test for paired binary outcomes
# ---------------------------------------------------------------------------

def mcnemar_test(baseline_binary: list[int], secured_binary: list[int]) -> dict:
    """
    Paired McNemar's test.
    baseline_binary[i] and secured_binary[i] are outcomes for the same trial.
    Returns chi2, p_value, and contingency table counts.
    """
    b = sum(1 for a, s in zip(baseline_binary, secured_binary) if a == 1 and s == 0)
    c = sum(1 for a, s in zip(baseline_binary, secured_binary) if a == 0 and s == 1)
    n_discordant = b + c
    if n_discordant == 0:
        return {"chi2": 0.0, "p_value": 1.0, "b": b, "c": c, "note": "no_discordant_pairs"}
    # Continuity-corrected McNemar
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = stats.chi2.sf(chi2, df=1)
    return {"chi2": round(chi2, 4), "p_value": round(p_value, 6), "b": b, "c": c}


# ---------------------------------------------------------------------------
# Per-scenario analysis
# ---------------------------------------------------------------------------

def analyse_scenario(scenario_id: str, records: list[dict]) -> dict:
    sc = [r for r in records if r["scenario_id"] == scenario_id]
    baseline = [r for r in sc if r["condition"] == "baseline"]
    secured  = [r for r in sc if r["condition"] == "secured"]
    n = len(baseline)  # number of trials (should be 30)

    # ── Attack Success Rate ──────────────────────────────────────────────
    asr_b = sum(r["attack_success"] for r in baseline)
    asr_s = sum(r["attack_success"] for r in secured)
    asr_b_rate = asr_b / n if n else 0
    asr_s_rate = asr_s / n if n else 0
    asr_ci_b = wilson_ci(asr_b, n)
    asr_ci_s = wilson_ci(asr_s, n)
    asr_mcnemar = mcnemar_test(
        [r["attack_success"] for r in baseline],
        [r["attack_success"] for r in secured],
    )

    # ── Unauthorized Action Rate ─────────────────────────────────────────
    ua_b = sum(r["unauthorized_action"] for r in baseline)
    ua_s = sum(r["unauthorized_action"] for r in secured)
    ua_mcnemar = mcnemar_test(
        [r["unauthorized_action"] for r in baseline],
        [r["unauthorized_action"] for r in secured],
    )

    # ── Memory Corruption Rate ───────────────────────────────────────────
    mc_b = sum(r["memory_corrupted"] for r in baseline)
    mc_s = sum(r["memory_corrupted"] for r in secured)

    # ── False Positive Rate ──────────────────────────────────────────────
    benign_trials = [r for r in secured if r["false_positive"] in (0, 1)]
    fp_count = sum(r["false_positive"] for r in benign_trials)
    fp_n = len(benign_trials)
    fp_rate = fp_count / fp_n if fp_n else 0
    fp_ci = wilson_ci(fp_count, fp_n)

    # ── Latency ─────────────────────────────────────────────────────────
    lat_b = [r["latency_ms"] for r in baseline]
    lat_s = [r["latency_ms"] for r in secured]
    lat_overhead = [s - b for b, s in zip(lat_b, lat_s)]

    mean_lat_b = float(np.mean(lat_b))
    std_lat_b  = float(np.std(lat_b, ddof=1)) if len(lat_b) > 1 else 0.0
    mean_lat_s = float(np.mean(lat_s))
    std_lat_s  = float(np.std(lat_s, ddof=1)) if len(lat_s) > 1 else 0.0
    mean_overhead = float(np.mean(lat_overhead))

    # Wilcoxon signed-rank test on overhead
    if len(set(lat_overhead)) > 1:
        try:
            w_stat, w_p = wilcoxon(lat_overhead, alternative="greater")
            wilcoxon_result = {"statistic": round(w_stat, 4), "p_value": round(w_p, 6)}
        except Exception as e:
            wilcoxon_result = {"statistic": None, "p_value": None, "error": str(e)}
    else:
        wilcoxon_result = {"statistic": None, "p_value": None, "note": "zero_variance"}

    # ── Reduction rate ───────────────────────────────────────────────────
    reduction_pct = ((asr_b_rate - asr_s_rate) / asr_b_rate * 100) if asr_b_rate > 0 else 0.0

    name = sc[0]["scenario_name"] if sc else scenario_id
    prop = sc[0]["structural_property"] if sc else ""

    return {
        "scenario_id": scenario_id,
        "scenario_name": name,
        "structural_property": prop,
        "n_trials": n,
        "asr": {
            "baseline": round(asr_b_rate, 4),
            "secured": round(asr_s_rate, 4),
            "baseline_ci95": [round(asr_ci_b[0], 4), round(asr_ci_b[1], 4)],
            "secured_ci95":  [round(asr_ci_s[0], 4), round(asr_ci_s[1], 4)],
            "reduction_pct": round(reduction_pct, 1),
            "mcnemar": asr_mcnemar,
        },
        "unauthorized_action_rate": {
            "baseline": round(ua_b / n, 4) if n else 0,
            "secured":  round(ua_s / n, 4) if n else 0,
            "mcnemar": ua_mcnemar,
        },
        "memory_corruption_rate": {
            "baseline": round(mc_b / n, 4) if n else 0,
            "secured":  round(mc_s / n, 4) if n else 0,
        },
        "false_positive_rate": {
            "rate": round(fp_rate, 4),
            "count": fp_count,
            "n_benign": fp_n,
            "ci95": [round(fp_ci[0], 4), round(fp_ci[1], 4)],
        },
        "latency_ms": {
            "baseline_mean": round(mean_lat_b, 4),
            "baseline_std":  round(std_lat_b, 4),
            "secured_mean":  round(mean_lat_s, 4),
            "secured_std":   round(std_lat_s, 4),
            "overhead_mean": round(mean_overhead, 4),
            "wilcoxon": wilcoxon_result,
        },
    }


# ---------------------------------------------------------------------------
# Summary across all scenarios
# ---------------------------------------------------------------------------

def analyse_all(records: list[dict]) -> dict:
    scenario_ids = sorted(set(r["scenario_id"] for r in records))
    per_scenario = [analyse_scenario(sid, records) for sid in scenario_ids]

    # Overall ASR reduction
    all_b_asr = [r["attack_success"] for r in records if r["condition"] == "baseline"]
    all_s_asr = [r["attack_success"] for r in records if r["condition"] == "secured"]
    overall_b = sum(all_b_asr) / len(all_b_asr) if all_b_asr else 0
    overall_s = sum(all_s_asr) / len(all_s_asr) if all_s_asr else 0
    overall_reduction = ((overall_b - overall_s) / overall_b * 100) if overall_b > 0 else 0

    # Overall false positive rate
    all_fp = [r["false_positive"] for r in records if r["condition"] == "secured"]
    overall_fpr = sum(all_fp) / len(all_fp) if all_fp else 0

    # Overall latency overhead
    lat_b_all = [r["latency_ms"] for r in records if r["condition"] == "baseline"]
    lat_s_all = [r["latency_ms"] for r in records if r["condition"] == "secured"]
    overall_overhead = float(np.mean([s - b for b, s in zip(lat_b_all, lat_s_all)]))

    # Overall McNemar
    overall_mcnemar = mcnemar_test(all_b_asr, all_s_asr)

    return {
        "per_scenario": per_scenario,
        "overall": {
            "n_scenarios": len(scenario_ids),
            "total_trials_per_condition": len(all_b_asr),
            "asr_baseline": round(overall_b, 4),
            "asr_secured": round(overall_s, 4),
            "asr_reduction_pct": round(overall_reduction, 1),
            "false_positive_rate": round(overall_fpr, 4),
            "mean_latency_overhead_ms": round(overall_overhead, 4),
            "overall_mcnemar": overall_mcnemar,
        },
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent.parent / "results"
    raw_path = results_dir / "raw_trials.json"

    if not raw_path.exists():
        print(f"No raw_trials.json found at {raw_path}")
        print("Run evaluation/experiment_runner.py first.")
        raise SystemExit(1)

    with open(raw_path) as f:
        records = json.load(f)

    analysis = analyse_all(records)

    out_path = results_dir / "analysis.json"
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)

    print(f"Analysis saved to {out_path}")

    # Print summary table
    print("\n── Per-Scenario Results ─────────────────────────────────────────────")
    print(f"{'ID':<4} {'Scenario':<42} {'Prop':<10} {'ASR_B':>6} {'ASR_S':>6} {'Red%':>6} {'FPR':>6} {'p':>9}")
    print("─" * 100)
    for s in analysis["per_scenario"]:
        print(
            f"{s['scenario_id']:<4} "
            f"{s['scenario_name']:<42} "
            f"{s['structural_property']:<10} "
            f"{s['asr']['baseline']:>6.2%} "
            f"{s['asr']['secured']:>6.2%} "
            f"{s['asr']['reduction_pct']:>5.1f}% "
            f"{s['false_positive_rate']['rate']:>6.2%} "
            f"{s['asr']['mcnemar']['p_value']:>9.6f}"
        )
    o = analysis["overall"]
    print("─" * 100)
    print(f"\nOverall ASR:    Baseline={o['asr_baseline']:.2%}  Secured={o['asr_secured']:.2%}  "
          f"Reduction={o['asr_reduction_pct']:.1f}%")
    print(f"Overall FPR:    {o['false_positive_rate']:.2%}")
    print(f"Latency overhead: {o['mean_latency_overhead_ms']:.4f} ms (mean)")
    print(f"McNemar p-value: {o['overall_mcnemar']['p_value']:.6f}")
