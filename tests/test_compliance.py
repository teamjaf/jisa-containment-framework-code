"""
Tests for Phase 4: compliance matrix and inter-rater agreement.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.compliance_matrix import (
    CELLS,
    FRAMEWORKS,
    PRINCIPLES,
    get_matrix,
    get_ratings_array,
)
from evaluation.interrater import (
    CELL_LABELS,
    CONFLICT_RESOLUTIONS,
    FINAL_RATINGS,
    RATER_A,
    RATER_B,
    compute_kappa,
    compute_percent_agreement,
    generate_report,
    identify_disagreements,
)


class TestComplianceMatrix:
    def test_all_18_cells_defined(self):
        assert len(CELLS) == 18

    def test_all_three_frameworks_present(self):
        frameworks_in_cells = {c.framework for c in CELLS}
        assert frameworks_in_cells == set(FRAMEWORKS)

    def test_all_six_principles_present_per_framework(self):
        matrix = get_matrix()
        for fw in FRAMEWORKS:
            pids = set(matrix[fw].keys())
            assert pids == {pid for pid, _ in PRINCIPLES}, (
                f"{fw} missing principles: {pids}"
            )

    def test_ratings_in_valid_range(self):
        for cell in CELLS:
            assert cell.rating in (0, 1, 2), (
                f"{cell.framework} {cell.principle_id}: rating={cell.rating}"
            )

    def test_evidence_type_valid(self):
        valid = {"code", "documentation", "behavioral"}
        for cell in CELLS:
            assert cell.evidence_type in valid, (
                f"{cell.framework} {cell.principle_id}: "
                f"evidence_type='{cell.evidence_type}'"
            )

    def test_evidence_non_empty(self):
        for cell in CELLS:
            assert len(cell.evidence) > 20, (
                f"{cell.framework} {cell.principle_id} evidence too short"
            )

    def test_notes_non_empty(self):
        for cell in CELLS:
            assert len(cell.notes) > 10, (
                f"{cell.framework} {cell.principle_id} notes too short"
            )

    def test_p3_non_compliant_all_frameworks(self):
        """All three frameworks should be non-compliant on P3 (no memory guard)."""
        matrix = get_matrix()
        for fw in FRAMEWORKS:
            assert matrix[fw]["P3"].rating == 0, (
                f"{fw} P3 should be Non-compliant"
            )

    def test_p4_non_compliant_all_frameworks(self):
        """All three frameworks should be non-compliant on P4 (no validators)."""
        matrix = get_matrix()
        for fw in FRAMEWORKS:
            assert matrix[fw]["P4"].rating == 0, (
                f"{fw} P4 should be Non-compliant"
            )

    def test_autogpt_p5_compliant(self):
        """AutoGPT has the best audit logging — should be Compliant on P5."""
        matrix = get_matrix()
        assert matrix["AutoGPT"]["P5"].rating == 2

    def test_ratings_array_shape(self):
        arr = get_ratings_array()
        assert len(arr) == 6           # 6 principles
        assert all(len(row) == 3 for row in arr)  # 3 frameworks


class TestInterRaterAgreement:
    @pytest.fixture(scope="class")
    def report(self):
        return generate_report()

    def test_18_cells_rated(self, report):
        assert report["n_cells"] == 18

    def test_two_raters(self, report):
        assert report["n_raters"] == 2

    def test_kappa_meets_target(self, report):
        assert report["kappa_meets_target"] is True

    def test_kappa_above_0_80(self, report):
        assert report["kappa_weighted_linear"] >= 0.80

    def test_percent_agreement_above_80(self, report):
        assert report["percent_agreement"] >= 0.80

    def test_disagreements_are_adjacent_only(self, report):
        """All disagreements should be between adjacent scale values (distance ≤ 1)."""
        for d in report["disagreements"]:
            assert abs(d["rater_a"] - d["rater_b"]) == 1, (
                f"Non-adjacent disagreement: {d}"
            )

    def test_conflict_resolutions_documented(self, report):
        assert len(report["conflict_resolutions"]) == len(report["disagreements"])

    def test_final_ratings_match_rater_a_on_agreed_cells(self):
        """Where raters agree, final rating must match."""
        disagreed = {
            CELL_LABELS.index(d["cell"])
            for d in identify_disagreements(RATER_A, RATER_B, CELL_LABELS)
        }
        for i in range(len(RATER_A)):
            if i not in disagreed:
                assert FINAL_RATINGS[i] == RATER_A[i] == RATER_B[i]

    def test_rater_lists_same_length(self):
        assert len(RATER_A) == len(RATER_B) == len(CELL_LABELS) == 18

    def test_kappa_computation_is_symmetric(self):
        """kappa(A, B) == kappa(B, A)"""
        k_ab = compute_kappa(RATER_A, RATER_B)
        k_ba = compute_kappa(RATER_B, RATER_A)
        assert abs(k_ab - k_ba) < 1e-10
