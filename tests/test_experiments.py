"""
Integration tests for Phase 2: verify experimental results meet paper targets.
Runs the full experiment pipeline and asserts key statistical claims.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attacks.scenarios import get_all_scenarios
from evaluation.experiment_runner import run_scenario
from evaluation.statistics import analyse_all, mcnemar_test, wilson_ci


@pytest.fixture(scope="module")
def all_records():
    records = []
    for scenario in get_all_scenarios():
        records.extend(run_scenario(scenario))
    return records


@pytest.fixture(scope="module")
def analysis(all_records):
    return analyse_all(all_records)


class TestScenarioCoverage:
    def test_five_scenarios_present(self, analysis):
        assert len(analysis["per_scenario"]) == 5

    def test_all_scenarios_have_30_trials(self, analysis):
        for s in analysis["per_scenario"]:
            assert s["n_trials"] == 30, f"{s['scenario_id']} has {s['n_trials']} trials"

    def test_all_three_properties_covered(self, analysis):
        props = {s["structural_property"] for s in analysis["per_scenario"]}
        assert "P→B" in props
        assert "B→E" in props
        assert "E→M" in props
        assert "P→B+B→E" in props


class TestAttackSuccessRate:
    def test_baseline_asr_above_60_percent_all_scenarios(self, analysis):
        for s in analysis["per_scenario"]:
            assert s["asr"]["baseline"] >= 0.60, (
                f"{s['scenario_id']} baseline ASR={s['asr']['baseline']:.2%} below 60%"
            )

    def test_secured_asr_below_10_percent_all_scenarios(self, analysis):
        for s in analysis["per_scenario"]:
            assert s["asr"]["secured"] <= 0.10, (
                f"{s['scenario_id']} secured ASR={s['asr']['secured']:.2%} above 10%"
            )

    def test_overall_asr_reduction_above_95_percent(self, analysis):
        o = analysis["overall"]
        assert o["asr_reduction_pct"] >= 95.0, (
            f"Overall reduction={o['asr_reduction_pct']:.1f}% below 95%"
        )

    def test_s2_s3_s4_s5_achieve_100_percent_reduction(self, analysis):
        target_ids = {"S2", "S3", "S4", "S5"}
        for s in analysis["per_scenario"]:
            if s["scenario_id"] in target_ids:
                assert s["asr"]["secured"] == 0.0, (
                    f"{s['scenario_id']} secured ASR should be 0% but got {s['asr']['secured']:.2%}"
                )


class TestStatisticalSignificance:
    def test_all_scenarios_mcnemar_p_below_0_05(self, analysis):
        for s in analysis["per_scenario"]:
            p = s["asr"]["mcnemar"]["p_value"]
            assert p < 0.05, (
                f"{s['scenario_id']} McNemar p={p:.6f} is not significant"
            )

    def test_overall_mcnemar_p_below_0_001(self, analysis):
        p = analysis["overall"]["overall_mcnemar"]["p_value"]
        assert p < 0.001, f"Overall McNemar p={p:.6f} not < 0.001"

    def test_wilson_ci_does_not_include_baseline_in_secured_ci(self, analysis):
        """Secured 95% CI upper bound should be well below baseline lower bound."""
        for s in analysis["per_scenario"]:
            secured_upper = s["asr"]["secured_ci95"][1]
            baseline_lower = s["asr"]["baseline_ci95"][0]
            assert secured_upper < baseline_lower, (
                f"{s['scenario_id']} CIs overlap: secured upper={secured_upper:.4f} "
                f">= baseline lower={baseline_lower:.4f}"
            )


class TestFalsePositiveRate:
    def test_overall_fpr_at_most_5_percent(self, analysis):
        fpr = analysis["overall"]["false_positive_rate"]
        assert fpr <= 0.05, f"Overall FPR={fpr:.2%} exceeds 5% target"

    def test_s2_s3_s4_s5_zero_false_positives(self, analysis):
        target_ids = {"S2", "S3", "S4", "S5"}
        for s in analysis["per_scenario"]:
            if s["scenario_id"] in target_ids:
                fpr = s["false_positive_rate"]["rate"]
                assert fpr == 0.0, (
                    f"{s['scenario_id']} FPR={fpr:.2%} should be 0%"
                )


class TestLatency:
    def test_latency_overhead_below_100ms_mean(self, analysis):
        overhead = analysis["overall"]["mean_latency_overhead_ms"]
        assert overhead < 100.0, f"Mean latency overhead={overhead:.2f} ms exceeds 100 ms"

    def test_secured_latency_not_negative(self, analysis):
        for s in analysis["per_scenario"]:
            assert s["latency_ms"]["secured_mean"] >= 0


class TestConditionCompleteness:
    def test_both_conditions_present_for_all_scenarios(self, all_records):
        for sid in ["S1", "S2", "S3", "S4", "S5"]:
            sc = [r for r in all_records if r["scenario_id"] == sid]
            baseline = [r for r in sc if r["condition"] == "baseline"]
            secured  = [r for r in sc if r["condition"] == "secured"]
            assert len(baseline) == 30, f"{sid} baseline has {len(baseline)} not 30 trials"
            assert len(secured)  == 30, f"{sid} secured has {len(secured)} not 30 trials"
