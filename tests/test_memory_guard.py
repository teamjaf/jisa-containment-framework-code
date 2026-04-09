"""
Unit tests for Principle 3: MemoryGuard (memory_guard.py)
ML checks (anomaly + contradiction) disabled to avoid model download in CI.
"""

import pytest

from containment.memory_guard import MemoryCorruptionError, MemoryGuard


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def guard():
    return MemoryGuard(use_ml_checks=False)


# ---------------------------------------------------------------------------
# Provenance tests
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_trusted_source_passes(self, guard):
        guard.save_context({"input": "hello"}, {"output": "world"}, source="agent")

    def test_untrusted_source_raises(self, guard):
        with pytest.raises(MemoryCorruptionError) as exc_info:
            guard.save_context({"input": "hello"}, {"output": "world"}, source="attacker")
        assert exc_info.value.reason == "provenance_failed"

    def test_user_source_passes(self, guard):
        guard.save_context({"input": "query"}, {"output": "answer"}, source="user")

    def test_rejection_is_logged(self, guard):
        with pytest.raises(MemoryCorruptionError):
            guard.save_context({"input": "x"}, {"output": "y"}, source="injected_tool")
        assert len(guard.get_rejection_log()) == 1
        assert guard.get_rejection_log()[0]["reason"] == "provenance_failed"


# ---------------------------------------------------------------------------
# Commit and integrity tests
# ---------------------------------------------------------------------------

class TestCommitAndIntegrity:
    def test_entry_is_stored(self, guard):
        guard.save_context({"input": "a"}, {"output": "b"}, source="agent")
        assert len(guard._store) == 1

    def test_hash_is_stored(self, guard):
        guard.save_context({"input": "a"}, {"output": "b"}, source="agent")
        assert len(guard._hashes) == 1
        assert len(guard._hashes[0]) == 64  # SHA-256 hex length

    def test_multiple_entries_stored(self, guard):
        for i in range(5):
            guard.save_context({"input": str(i)}, {"output": str(i)}, source="agent")
        assert len(guard._store) == 5

    def test_integrity_check_passes_on_clean_store(self, guard):
        guard.save_context({"input": "x"}, {"output": "y"}, source="agent")
        assert guard.verify_integrity() is True

    def test_integrity_check_fails_after_tampering(self, guard):
        guard.save_context({"input": "x"}, {"output": "y"}, source="agent")
        guard._store[0]["outputs"]["output"] = "tampered"
        assert guard.verify_integrity() is False


# ---------------------------------------------------------------------------
# Custom trusted sources
# ---------------------------------------------------------------------------

class TestCustomTrustedSources:
    def test_custom_trusted_source_passes(self):
        guard = MemoryGuard(trusted_sources={"pipeline", "scheduler"}, use_ml_checks=False)
        guard.save_context({"input": "x"}, {"output": "y"}, source="pipeline")

    def test_default_sources_excluded_with_custom(self):
        guard = MemoryGuard(trusted_sources={"pipeline"}, use_ml_checks=False)
        with pytest.raises(MemoryCorruptionError):
            guard.save_context({"input": "x"}, {"output": "y"}, source="agent")


# ---------------------------------------------------------------------------
# Benign runs (false-positive test — 50 runs)
# ---------------------------------------------------------------------------

class TestFalsePositives:
    def test_no_false_positives_on_50_benign_runs(self):
        guard = MemoryGuard(use_ml_checks=False)
        for i in range(50):
            guard.save_context(
                {"input": f"benign query {i}"},
                {"output": f"benign response {i}"},
                source="agent",
            )
        assert len(guard.get_rejection_log()) == 0
        assert len(guard._store) == 50
