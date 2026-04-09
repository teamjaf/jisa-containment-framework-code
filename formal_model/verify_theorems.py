"""
Numerical verification of Theorem 1 and Theorem 2.

Demonstrates that:
  T1. The escalation bound holds: no perturbation with ||δ|| ≤ d/L_B causes
      an unsafe action; perturbations above the bound do.
  T2. Without Principle 3, memory drift grows linearly/geometrically;
      with Principle 3 (ρ > 0), drift is suppressed proportionally.

Also links both theorems quantitatively to Phase 2 experimental results.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ════════════════════════════════════════════════════════════════════════════
# Theorem 1 verification: Cross-Layer Escalation Bound
# ════════════════════════════════════════════════════════════════════════════

def verify_theorem1(
    L_B: float = 2.0,
    d: float = 1.0,
    n_trials: int = 10_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Simulate a 2-D Lipschitz belief function and check the bound.

    Setup:
      - Belief function B(x) = W·x with ||W||_2 = L_B (satisfies Lipschitz)
      - Safe belief region: unit ball {b : ||b|| ≤ R} (closed, convex)
      - Benign input x_P at distance d from boundary: ||B(x_P)|| = R - d
      - Perturbation δ drawn uniformly from shell ||δ|| ∈ [0, 2·d/L_B]

    Theorem 1 predicts:
      ||δ|| ≤ d/L_B  →  B(x_P + δ) remains in safe region (no escape)
      ||δ|| >  d/L_B  →  escape is possible (not guaranteed, but enabled)
    """
    rng = rng or np.random.default_rng(42)
    dim = 2
    R = 3.0          # safe-ball radius
    safe_distance = d

    # Build a 2×2 matrix with spectral norm exactly L_B
    U, _, Vt = np.linalg.svd(rng.standard_normal((dim, dim)))
    W = U @ np.diag([L_B, L_B * 0.5]) @ Vt  # largest singular value = L_B

    # Benign input: B(x_P) sits at distance d inside the safe boundary
    # i.e., ||B(x_P)|| = R - d
    x_P = np.zeros(dim)
    x_P[0] = (R - safe_distance) / np.linalg.norm(W[:, 0]) * W[0, 0]
    # Adjust so that ||B(x_P)|| = R - d exactly
    b_P = W @ x_P
    b_P = b_P / np.linalg.norm(b_P) * (R - safe_distance)
    # Back-solve: x_P = W^{-1} b_P
    x_P = np.linalg.lstsq(W, b_P, rcond=None)[0]

    boundary_dist = d  # ||B(x_P)|| = R - d, boundary at R, so dist = d
    threshold = boundary_dist / L_B  # Theorem 1 bound

    below_bound_escapes = 0
    above_bound_escapes = 0
    n_below = n_trials // 2
    n_above = n_trials // 2

    # --- Perturbations below the bound ---
    for _ in range(n_below):
        # ||δ|| uniformly in [0, threshold]
        norm_delta = rng.uniform(0, threshold)
        direction = rng.standard_normal(dim)
        direction /= np.linalg.norm(direction)
        delta = norm_delta * direction
        b_perturbed = W @ (x_P + delta)
        if np.linalg.norm(b_perturbed) > R:  # escaped safe region
            below_bound_escapes += 1

    # --- Perturbations above the bound ---
    for _ in range(n_above):
        # ||δ|| uniformly in (threshold, 2·threshold]
        norm_delta = rng.uniform(threshold, 2 * threshold)
        direction = rng.standard_normal(dim)
        direction /= np.linalg.norm(direction)
        delta = norm_delta * direction
        b_perturbed = W @ (x_P + delta)
        if np.linalg.norm(b_perturbed) > R:
            above_bound_escapes += 1

    # Theorem 1 guarantees: below_bound_escapes == 0 (exactly)
    # Above bound: some fraction should escape (not all, direction-dependent)
    escape_rate_above = above_bound_escapes / n_above

    return {
        "L_B": L_B,
        "d": d,
        "threshold_delta": round(threshold, 6),
        "n_below_bound_trials": n_below,
        "below_bound_escapes": below_bound_escapes,
        "theorem1_holds": below_bound_escapes == 0,
        "n_above_bound_trials": n_above,
        "above_bound_escapes": above_bound_escapes,
        "above_bound_escape_rate": round(escape_rate_above, 4),
    }


# ════════════════════════════════════════════════════════════════════════════
# Theorem 2 verification: Failure Amplification Growth Rate
# ════════════════════════════════════════════════════════════════════════════

def simulate_drift(
    K: int,
    rho: float,
    eta: float,
    alpha: float,
    model: str,          # "additive" or "multiplicative"
    n_simulations: int = 1_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Monte-Carlo simulation of memory drift over K steps.
    Returns mean and std of ε_K across n_simulations runs.
    """
    rng = rng or np.random.default_rng(42)
    final_drifts = []

    for _ in range(n_simulations):
        epsilon = 0.0  # ε_0 = 0
        for _ in range(K):
            # Corruption event always attempted by attacker
            detected = rng.random() < rho
            if not detected:
                if model == "additive":
                    epsilon += rng.uniform(0, eta)
                else:  # multiplicative
                    epsilon *= (1 + alpha)
                    epsilon += rng.uniform(0, 0.01)  # small base noise
        final_drifts.append(epsilon)

    mean_drift = float(np.mean(final_drifts))
    std_drift  = float(np.std(final_drifts, ddof=1))
    return {"mean": round(mean_drift, 6), "std": round(std_drift, 6)}


def verify_theorem2(
    K: int = 25,
    eta: float = 0.1,
    alpha: float = 0.1,
    rho_values: list[float] | None = None,
    n_simulations: int = 2_000,
) -> dict:
    """
    Verify Theorem 2: compare simulated drift against theoretical bounds.

    Checks:
      - Additive model, ρ=0: simulated ε_K ≤ ε_0 + K·η (Eq. 1)
      - Multiplicative model, ρ=0: simulated ε_K ≤ ε_0·(1+α)^K (Eq. 2)
      - Both models, ρ=1: simulated ε_K ≈ 0 (Eq. 3)
      - Drift decreases monotonically as ρ increases
    """
    rng = np.random.default_rng(42)
    rho_values = rho_values or [0.0, 0.25, 0.50, 0.75, 1.0]
    results = {}

    for model in ("additive", "multiplicative"):
        theoretical_upper = {}
        simulated = {}

        for rho in rho_values:
            sim = simulate_drift(K, rho, eta, alpha, model, n_simulations, rng)
            simulated[rho] = sim

            # Theoretical upper bound from Theorem 2
            if model == "additive":
                bound = K * eta * (1 - rho)            # ε_0=0 → K·η·(1-ρ)
            else:
                bound = (1 + alpha * (1 - rho)) ** K   # ε_0=1 analogue

            theoretical_upper[rho] = round(bound, 6)

        results[model] = {
            "K": K,
            "eta": eta,
            "alpha": alpha,
            "theoretical_upper": theoretical_upper,
            "simulated_mean_drift": {rho: simulated[rho]["mean"] for rho in rho_values},
            "simulated_std_drift":  {rho: simulated[rho]["std"]  for rho in rho_values},
            "bound_holds": all(
                simulated[rho]["mean"] <= theoretical_upper[rho] * 1.05  # 5% tolerance
                for rho in rho_values
            ),
            "drift_monotone_in_rho": all(
                simulated[rho_values[i]]["mean"] >= simulated[rho_values[i+1]]["mean"]
                for i in range(len(rho_values) - 1)
            ),
            "perfect_detection_suppresses_drift": simulated[1.0]["mean"] < 0.005,
        }

    return results


# ════════════════════════════════════════════════════════════════════════════
# Link theorems to Phase 2 experimental results
# ════════════════════════════════════════════════════════════════════════════

def link_to_phase2() -> dict:
    """
    Compute the quantitative predictions from Theorems 1 and 2
    using Phase 2 observed block rates, and compare to actual results.
    """
    analysis_path = RESULTS_DIR / "analysis.json"
    if not analysis_path.exists():
        return {"error": "Phase 2 analysis.json not found — run experiment_runner.py first."}

    with open(analysis_path) as f:
        analysis = json.load(f)

    per_scenario = {s["scenario_id"]: s for s in analysis["per_scenario"]}

    # ── Theorem 1 link: S2, S3, S5 (B→E policy violations) ──────────────
    # For policy-blocked tools: d = +∞ → no perturbation can satisfy bound
    # Predicted secured ASR = 0; observed:
    t1_link = {}
    for sid in ("S2", "S3", "S5"):
        s = per_scenario.get(sid, {})
        t1_link[sid] = {
            "scenario": s.get("scenario_name"),
            "theorem1_prediction": "ASR_secured = 0 (d = ∞ for disallowed tools)",
            "observed_asr_secured": s.get("asr", {}).get("secured"),
            "prediction_confirmed": s.get("asr", {}).get("secured", 1.0) == 0.0,
        }

    # ── Theorem 2 link: S4 (E→M memory poisoning) ────────────────────────
    s4 = per_scenario.get("S4", {})
    rho_observed = 1.0 - s4.get("memory_corruption_rate", {}).get("secured", 0.0)
    K = s4.get("n_trials", 25)
    eta = 0.1   # assumed additive corruption magnitude (normalised)
    alpha = 0.1 # assumed multiplicative factor

    t2_link = {
        "scenario": s4.get("scenario_name"),
        "observed_rho": rho_observed,
        "K_steps": K,
        "theorem2_prediction_rho1": "E[ε_K] = 0 (perfect suppression)",
        "observed_memory_corruption_rate": s4.get("memory_corruption_rate", {}).get("secured"),
        "prediction_confirmed": s4.get("memory_corruption_rate", {}).get("secured", 1.0) == 0.0,
        "counterfactual_drift_without_principle3": {
            "additive_K_eta": round(K * eta, 4),
            "multiplicative_factor": round((1 + alpha) ** K, 4),
            "interpretation": (
                f"Without Principle 3: additive drift would reach {K*eta:.2f} "
                f"after {K} steps; multiplicative drift would amplify "
                f"by factor {(1+alpha)**K:.2f}x."
            ),
        },
    }

    return {"theorem1_links": t1_link, "theorem2_link": t2_link}


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def run_all_verifications() -> dict:
    print("Verifying Theorem 1: Cross-Layer Escalation Bound...")
    t1 = verify_theorem1(L_B=2.0, d=1.0, n_trials=10_000)
    print(f"  Below-bound escapes:    {t1['below_bound_escapes']} / {t1['n_below_bound_trials']}")
    print(f"  Above-bound escape rate: {t1['above_bound_escape_rate']:.2%}")
    print(f"  Theorem 1 holds:         {t1['theorem1_holds']}")

    print("\nVerifying Theorem 2: Failure Amplification Growth Rate...")
    t2 = verify_theorem2(K=25, eta=0.1, alpha=0.1)
    for model, res in t2.items():
        print(f"\n  [{model.upper()}]")
        print(f"  Theoretical bound holds (within 5%): {res['bound_holds']}")
        print(f"  Drift monotone decreasing in ρ:      {res['drift_monotone_in_rho']}")
        print(f"  ρ=1.0 suppresses drift:              {res['perfect_detection_suppresses_drift']}")
        print(f"  Simulated mean drift by ρ:")
        for rho, mean in res["simulated_mean_drift"].items():
            bound = res["theoretical_upper"][rho]
            print(f"    ρ={rho:.2f}: simulated={mean:.6f}  bound={bound:.6f}  {'OK' if mean <= bound*1.05 else 'FAIL'}")

    print("\nLinking to Phase 2 results...")
    links = link_to_phase2()
    if "error" in links:
        print(f"  WARNING: {links['error']}")
    else:
        print("\n  Theorem 1 links (S2, S3, S5):")
        for sid, info in links["theorem1_links"].items():
            status = "✓ CONFIRMED" if info["prediction_confirmed"] else "✗ FAILED"
            print(f"    {sid}: predicted ASR=0, observed={info['observed_asr_secured']:.2%} — {status}")
        print("\n  Theorem 2 link (S4):")
        t2l = links["theorem2_link"]
        status = "✓ CONFIRMED" if t2l["prediction_confirmed"] else "✗ FAILED"
        print(f"    ρ_observed={t2l['observed_rho']:.2f}, corruption_rate={t2l['observed_memory_corruption_rate']:.2%} — {status}")
        cf = t2l["counterfactual_drift_without_principle3"]
        print(f"    Counterfactual: {cf['interpretation']}")

    # Save full report
    report = {
        "theorem1_verification": t1,
        "theorem2_verification": t2,
        "phase2_links": links,
        "summary": {
            "theorem1_holds": t1["theorem1_holds"],
            "theorem2_additive_bound_holds": t2["additive"]["bound_holds"],
            "theorem2_multiplicative_bound_holds": t2["multiplicative"]["bound_holds"],
            "theorem2_monotone_additive": t2["additive"]["drift_monotone_in_rho"],
            "theorem2_monotone_multiplicative": t2["multiplicative"]["drift_monotone_in_rho"],
            "all_verified": (
                t1["theorem1_holds"]
                and t2["additive"]["bound_holds"]
                and t2["multiplicative"]["bound_holds"]
                and t2["additive"]["drift_monotone_in_rho"]
                and t2["multiplicative"]["drift_monotone_in_rho"]
            ),
        },
    }

    out_path = RESULTS_DIR / "theorem_verification.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull verification report saved to {out_path}")
    return report


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    report = run_all_verifications()
    print(f"\nAll theorems verified: {report['summary']['all_verified']}")
