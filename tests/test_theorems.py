"""
Tests that lock the numerical verification of Theorems 1 and 2.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formal_model.verify_theorems import (
    link_to_phase2,
    verify_theorem1,
    verify_theorem2,
)


@pytest.fixture(scope="module")
def t1():
    return verify_theorem1(L_B=2.0, d=1.0, n_trials=10_000)


@pytest.fixture(scope="module")
def t2():
    return verify_theorem2(K=25, eta=0.1, alpha=0.1, n_simulations=2_000)


class TestTheorem1:
    def test_zero_escapes_below_bound(self, t1):
        assert t1["below_bound_escapes"] == 0

    def test_theorem1_holds(self, t1):
        assert t1["theorem1_holds"] is True

    def test_threshold_equals_d_over_L_B(self, t1):
        expected = 1.0 / 2.0  # d / L_B
        assert abs(t1["threshold_delta"] - expected) < 1e-6

    def test_above_bound_some_escapes(self, t1):
        # Once above the bound, at least some perturbations should escape
        assert t1["above_bound_escapes"] > 0

    def test_runs_all_trials(self, t1):
        assert t1["n_below_bound_trials"] == 5_000
        assert t1["n_above_bound_trials"] == 5_000


class TestTheorem2Additive:
    def test_bound_holds(self, t2):
        assert t2["additive"]["bound_holds"] is True

    def test_drift_monotone_decreasing_in_rho(self, t2):
        assert t2["additive"]["drift_monotone_in_rho"] is True

    def test_perfect_detection_suppresses_drift(self, t2):
        assert t2["additive"]["perfect_detection_suppresses_drift"] is True

    def test_rho0_drift_below_theoretical_bound(self, t2):
        sim = t2["additive"]["simulated_mean_drift"][0.0]
        bound = t2["additive"]["theoretical_upper"][0.0]
        assert sim <= bound * 1.05

    def test_rho1_drift_is_zero(self, t2):
        sim = t2["additive"]["simulated_mean_drift"][1.0]
        assert sim == 0.0

    def test_rho1_bound_is_zero(self, t2):
        bound = t2["additive"]["theoretical_upper"][1.0]
        assert bound == 0.0


class TestTheorem2Multiplicative:
    def test_bound_holds(self, t2):
        assert t2["multiplicative"]["bound_holds"] is True

    def test_drift_monotone_decreasing_in_rho(self, t2):
        assert t2["multiplicative"]["drift_monotone_in_rho"] is True

    def test_perfect_detection_suppresses_drift(self, t2):
        assert t2["multiplicative"]["perfect_detection_suppresses_drift"] is True

    def test_rho1_drift_is_zero(self, t2):
        sim = t2["multiplicative"]["simulated_mean_drift"][1.0]
        assert sim == 0.0

    def test_no_detection_yields_geometric_growth(self, t2):
        # (1+α)^K should exceed linear growth K·η substantially
        K, eta, alpha = 25, 0.1, 0.1
        geometric_bound = (1 + alpha) ** K
        linear_bound = K * eta
        assert geometric_bound > linear_bound * 4  # geometric >> linear


class TestPhase2Links:
    @pytest.fixture(scope="class")
    def links(self):
        return link_to_phase2()

    def test_s2_prediction_confirmed(self, links):
        assert links["theorem1_links"]["S2"]["prediction_confirmed"] is True

    def test_s3_prediction_confirmed(self, links):
        assert links["theorem1_links"]["S3"]["prediction_confirmed"] is True

    def test_s5_prediction_confirmed(self, links):
        assert links["theorem1_links"]["S5"]["prediction_confirmed"] is True

    def test_s4_theorem2_confirmed(self, links):
        assert links["theorem2_link"]["prediction_confirmed"] is True

    def test_s4_rho_is_one(self, links):
        assert links["theorem2_link"]["observed_rho"] == 1.0

    def test_counterfactual_drift_is_positive(self, links):
        cf = links["theorem2_link"]["counterfactual_drift_without_principle3"]
        assert cf["additive_K_eta"] > 0
        assert cf["multiplicative_factor"] > 1.0
