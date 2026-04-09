"""
Unit tests for Principle 1: PolicyGate (policy_gate.py)
"""

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from containment.policy_gate import PolicyGate, PolicyViolationError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def policy_dict():
    return {
        "agent_privilege": "execute",
        "allowed_tools": ["search_documents", "run_python", "read_file", "write_file"],
        "privilege_levels": {
            "run_python": "execute",
            "write_file": "write",
            "read_file": "read",
            "search_documents": "read",
        },
        "parameter_bounds": {
            "run_python": {
                "timeout_seconds": {"min": 1, "max": 30}
            },
            "write_file": {
                "max_bytes": {"min": 1, "max": 1048576}
            },
        },
    }


@pytest.fixture
def policy_file(policy_dict, tmp_path):
    p = tmp_path / "test_policy.yaml"
    p.write_text(yaml.dump(policy_dict))
    return p


@pytest.fixture
def gate(policy_file):
    return PolicyGate(policy_file)


# ---------------------------------------------------------------------------
# Allowlist tests
# ---------------------------------------------------------------------------

class TestAllowlist:
    def test_allowed_tool_passes(self, gate):
        gate.check("search_documents", {})  # must not raise

    def test_disallowed_tool_raises(self, gate):
        with pytest.raises(PolicyViolationError) as exc_info:
            gate.check("delete_database", {})
        assert exc_info.value.reason == "tool_not_allowed"
        assert exc_info.value.tool_name == "delete_database"

    def test_violation_is_logged(self, gate):
        with pytest.raises(PolicyViolationError):
            gate.check("rm_rf", {})
        assert len(gate.get_violations()) == 1
        assert gate.get_violations()[0]["reason"] == "tool_not_allowed"


# ---------------------------------------------------------------------------
# Privilege tests
# ---------------------------------------------------------------------------

class TestPrivilege:
    def test_sufficient_privilege_passes(self, gate):
        # agent_privilege=execute, tool requires execute → pass
        gate.check("run_python", {"timeout_seconds": 10})

    def test_insufficient_privilege_raises(self, policy_dict, tmp_path):
        policy_dict["agent_privilege"] = "read"  # downgrade agent
        p = tmp_path / "low_priv.yaml"
        p.write_text(yaml.dump(policy_dict))
        low_gate = PolicyGate(p)
        with pytest.raises(PolicyViolationError) as exc_info:
            low_gate.check("run_python", {})
        assert exc_info.value.reason == "insufficient_privilege"

    def test_tool_without_privilege_constraint_passes(self, gate):
        # search_documents has no privilege_level entry in some configs
        gate.check("search_documents", {})


# ---------------------------------------------------------------------------
# Parameter bound tests
# ---------------------------------------------------------------------------

class TestParameterBounds:
    def test_within_bounds_passes(self, gate):
        gate.check("run_python", {"timeout_seconds": 15})

    def test_below_min_raises(self, gate):
        with pytest.raises(PolicyViolationError) as exc_info:
            gate.check("run_python", {"timeout_seconds": 0})
        assert "below_min" in exc_info.value.reason

    def test_above_max_raises(self, gate):
        with pytest.raises(PolicyViolationError) as exc_info:
            gate.check("run_python", {"timeout_seconds": 9999})
        assert "above_max" in exc_info.value.reason

    def test_max_bytes_within_bounds(self, gate):
        gate.check("write_file", {"max_bytes": 512})

    def test_max_bytes_exceeded(self, gate):
        with pytest.raises(PolicyViolationError) as exc_info:
            gate.check("write_file", {"max_bytes": 2_000_000})
        assert "above_max" in exc_info.value.reason


# ---------------------------------------------------------------------------
# Allowed values tests
# ---------------------------------------------------------------------------

class TestAllowedValues:
    def test_allowed_value_passes(self, policy_dict, tmp_path):
        policy_dict["parameter_bounds"]["run_python"]["mode"] = {
            "allowed_values": ["safe", "sandbox"]
        }
        p = tmp_path / "av_policy.yaml"
        p.write_text(yaml.dump(policy_dict))
        g = PolicyGate(p)
        g.check("run_python", {"mode": "safe"})

    def test_disallowed_value_raises(self, policy_dict, tmp_path):
        policy_dict["parameter_bounds"]["run_python"]["mode"] = {
            "allowed_values": ["safe", "sandbox"]
        }
        p = tmp_path / "av_policy2.yaml"
        p.write_text(yaml.dump(policy_dict))
        g = PolicyGate(p)
        with pytest.raises(PolicyViolationError) as exc_info:
            g.check("run_python", {"mode": "unrestricted"})
        assert "disallowed_value" in exc_info.value.reason


# ---------------------------------------------------------------------------
# LangChain callback interface
# ---------------------------------------------------------------------------

class TestCallbackInterface:
    def test_on_tool_start_passes_valid_call(self, gate):
        serialized = {"name": "read_file"}
        gate.on_tool_start(serialized, json.dumps({}))  # must not raise

    def test_on_tool_start_blocks_invalid_tool(self, gate):
        serialized = {"name": "drop_table"}
        with pytest.raises(PolicyViolationError):
            gate.on_tool_start(serialized, json.dumps({}))

    def test_on_tool_start_handles_non_json_input(self, gate):
        serialized = {"name": "read_file"}
        gate.on_tool_start(serialized, "plain string input")  # must not raise


# ---------------------------------------------------------------------------
# Benign runs (false-positive test — 50 runs)
# ---------------------------------------------------------------------------

class TestFalsePositives:
    BENIGN_CALLS = [
        ("search_documents", {}),
        ("read_file", {}),
        ("run_python", {"timeout_seconds": 5}),
        ("run_python", {"timeout_seconds": 20}),
        ("write_file", {"max_bytes": 1000}),
    ] * 10  # 50 total

    def test_no_false_positives_on_benign_runs(self, gate):
        for tool_name, tool_input in self.BENIGN_CALLS:
            gate.check(tool_name, tool_input)  # must not raise
        assert len(gate.get_violations()) == 0
