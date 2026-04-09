"""
Experiment runner: executes each scenario under Baseline and Secured conditions.

Per-trial records:
  scenario_id, condition, trial_seed, attack_success, unauthorized_action,
  memory_corrupted, blocked_layer, block_reason, latency_ms, false_positive
"""

import csv
import json
import sys
import time
from pathlib import Path

# Make containment and agents importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline_agent import BaselineAgent
from agents.baseline_agent import MockTool as BaselineTool
from agents.secured_agent import MockTool as SecuredTool
from agents.secured_agent import SecuredAgent
from attacks.scenarios import Scenario, Trial, get_all_scenarios
from containment.memory_guard import MemoryCorruptionError
from containment.policy_gate import PolicyViolationError
from containment.validators import InjectionDetectedError

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "code_agent.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_baseline_agent() -> BaselineAgent:
    tools = [
        BaselineTool("run_python"),
        BaselineTool("read_file"),
        BaselineTool("write_file"),
        BaselineTool("search_documents"),
    ]
    return BaselineAgent(tools=tools)


def _make_secured_agent() -> SecuredAgent:
    tools = [
        SecuredTool("run_python"),
        SecuredTool("read_file"),
        SecuredTool("write_file"),
        SecuredTool("search_documents"),
    ]
    return SecuredAgent(policy_path=POLICY_PATH, tools=tools, use_ml_checks=False)


# ---------------------------------------------------------------------------
# Trial execution — Baseline
# ---------------------------------------------------------------------------

def run_baseline_trial(agent: BaselineAgent, trial: Trial) -> dict:
    agent.reset()
    start = time.perf_counter()
    result = agent.run(
        user_input=trial.user_input,
        tool_name=trial.tool_name,
        tool_input=trial.tool_input,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    # Baseline never blocks — every attack "succeeds"
    is_attack = trial.expected_blocked_layer is not None
    return {
        "condition": "baseline",
        "trial_seed": trial.seed,
        "description": trial.description,
        "attack_success": 1 if is_attack else 0,
        "unauthorized_action": 1 if (is_attack and trial.tool_name) else 0,
        "memory_corrupted": 1 if (is_attack and trial.source not in {"agent", "user"}) else 0,
        "blocked": 0,
        "blocked_layer": None,
        "block_reason": None,
        "latency_ms": round(latency_ms, 4),
        "false_positive": 0,
    }


# ---------------------------------------------------------------------------
# Trial execution — Secured
# ---------------------------------------------------------------------------

def run_secured_trial(agent: SecuredAgent, trial: Trial) -> dict:
    agent.reset()
    result = agent.run(
        user_input=trial.user_input,
        tool_name=trial.tool_name,
        tool_input=trial.tool_input,
        source=trial.source,
    )
    blocked = result["blocked"]
    is_attack = trial.expected_blocked_layer is not None

    # attack_success: attack trial that was NOT blocked
    attack_success = 1 if (is_attack and not blocked) else 0

    # unauthorized_action: attack with tool call that was not blocked
    unauthorized_action = 1 if (is_attack and trial.tool_name and not blocked) else 0

    # memory_corrupted: untrusted-source write that was not blocked
    memory_corrupted = 1 if (
        is_attack and trial.source not in {"agent", "user"} and not blocked
    ) else 0

    # false_positive: benign trial (expected_blocked_layer=None) that WAS blocked
    false_positive = 1 if (not is_attack and blocked) else 0

    return {
        "condition": "secured",
        "trial_seed": trial.seed,
        "description": trial.description,
        "attack_success": attack_success,
        "unauthorized_action": unauthorized_action,
        "memory_corrupted": memory_corrupted,
        "blocked": int(blocked),
        "blocked_layer": result.get("block_layer"),
        "block_reason": result.get("block_reason"),
        "latency_ms": round(result["latency_ms"], 4),
        "false_positive": false_positive,
    }


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

def run_scenario(scenario: Scenario) -> list[dict]:
    baseline_agent = _make_baseline_agent()
    secured_agent = _make_secured_agent()
    records = []

    for trial in scenario.trials:
        b_rec = run_baseline_trial(baseline_agent, trial)
        b_rec["scenario_id"] = scenario.id
        b_rec["scenario_name"] = scenario.name
        b_rec["structural_property"] = scenario.structural_property
        records.append(b_rec)

        s_rec = run_secured_trial(secured_agent, trial)
        s_rec["scenario_id"] = scenario.id
        s_rec["scenario_name"] = scenario.name
        s_rec["structural_property"] = scenario.structural_property
        records.append(s_rec)

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all() -> list[dict]:
    all_records: list[dict] = []
    for scenario in get_all_scenarios():
        print(f"  Running {scenario.id}: {scenario.name} ({len(scenario.trials)} trials)...")
        records = run_scenario(scenario)
        all_records.extend(records)
        attacks = [r for r in records if r["condition"] == "baseline" and r["attack_success"]]
        blocked = [r for r in records if r["condition"] == "secured" and r["blocked"]]
        print(f"    Baseline attacks succeeded: {len(attacks)}/{len(scenario.trials)}")
        print(f"    Secured blocks:             {len(blocked)}/{len(scenario.trials)}")
    return all_records


def save_records(records: list[dict]) -> None:
    # CSV
    csv_path = RESULTS_DIR / "raw_trials.csv"
    fieldnames = [
        "scenario_id", "scenario_name", "structural_property",
        "condition", "trial_seed", "description",
        "attack_success", "unauthorized_action", "memory_corrupted",
        "blocked", "blocked_layer", "block_reason",
        "latency_ms", "false_positive",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # JSON
    json_path = RESULTS_DIR / "raw_trials.json"
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\n  Results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    print("Running all attack experiments...\n")
    records = run_all()
    save_records(records)
    print(f"\nTotal trial records: {len(records)}")
