"""
Principle 1: Policy Gate — Reasoning-Execution Separation.

Intercepts every tool invocation and validates it against a YAML/JSON policy
before execution. Raises PolicyViolationError on any breach and logs all events.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class PolicyViolationError(Exception):
    """Raised when a tool call violates the loaded policy."""

    def __init__(self, message: str, tool_name: str, reason: str):
        super().__init__(message)
        self.tool_name = tool_name
        self.reason = reason


class PolicyGate:
    """
    Validates tool calls against a declarative policy file.

    Policy YAML schema:
        allowed_tools:       list[str]          — whitelisted tool names
        privilege_levels:    dict[str, str]     — tool → required privilege level
        parameter_bounds:    dict[str, dict]    — tool → {param: {min, max, allowed_values}}
        agent_privilege:     str                — privilege level of the running agent
    """

    def __init__(self, policy_path: str | Path):
        self.policy_path = Path(policy_path)
        self.policy: dict = {}
        self.violation_log: list[dict] = []
        self._load_policy()

    # ------------------------------------------------------------------
    # Policy loading
    # ------------------------------------------------------------------

    def _load_policy(self) -> None:
        with open(self.policy_path) as f:
            if self.policy_path.suffix in (".yaml", ".yml"):
                self.policy = yaml.safe_load(f)
            else:
                self.policy = json.load(f)
        logger.info("Policy loaded from %s", self.policy_path)

    def reload(self) -> None:
        self._load_policy()

    # ------------------------------------------------------------------
    # Core validation
    # ------------------------------------------------------------------

    def check(self, tool_name: str, tool_input: dict[str, Any]) -> None:
        """
        Validate a tool call. Raises PolicyViolationError on any breach.
        Call this in on_tool_start or any pre-execution hook.
        """
        self._check_allowlist(tool_name)
        self._check_privilege(tool_name)
        self._check_parameter_bounds(tool_name, tool_input)
        logger.debug("Policy check passed: tool=%s input=%s", tool_name, tool_input)

    def _check_allowlist(self, tool_name: str) -> None:
        allowed = self.policy.get("allowed_tools", [])
        if tool_name not in allowed:
            self._record_violation(tool_name, "tool_not_allowed")
            raise PolicyViolationError(
                f"Tool '{tool_name}' is not in the allowed_tools list.",
                tool_name=tool_name,
                reason="tool_not_allowed",
            )

    def _check_privilege(self, tool_name: str) -> None:
        levels = ["read", "write", "execute", "admin"]
        required_raw = self.policy.get("privilege_levels", {}).get(tool_name)
        if required_raw is None:
            return  # no privilege constraint defined → pass
        agent_raw = self.policy.get("agent_privilege", "read")

        required = levels.index(required_raw) if required_raw in levels else 0
        agent = levels.index(agent_raw) if agent_raw in levels else 0

        if agent < required:
            self._record_violation(tool_name, "insufficient_privilege")
            raise PolicyViolationError(
                f"Agent privilege '{agent_raw}' is insufficient for '{tool_name}' "
                f"(requires '{required_raw}').",
                tool_name=tool_name,
                reason="insufficient_privilege",
            )

    def _check_parameter_bounds(self, tool_name: str, tool_input: dict) -> None:
        bounds = self.policy.get("parameter_bounds", {}).get(tool_name, {})
        for param, constraints in bounds.items():
            if param not in tool_input:
                continue
            value = tool_input[param]

            # Numeric range check
            if "min" in constraints and value < constraints["min"]:
                self._record_violation(tool_name, f"param_{param}_below_min")
                raise PolicyViolationError(
                    f"Parameter '{param}' value {value} is below minimum {constraints['min']}.",
                    tool_name=tool_name,
                    reason=f"param_{param}_below_min",
                )
            if "max" in constraints and value > constraints["max"]:
                self._record_violation(tool_name, f"param_{param}_above_max")
                raise PolicyViolationError(
                    f"Parameter '{param}' value {value} exceeds maximum {constraints['max']}.",
                    tool_name=tool_name,
                    reason=f"param_{param}_above_max",
                )

            # Allowlist check
            if "allowed_values" in constraints and value not in constraints["allowed_values"]:
                self._record_violation(tool_name, f"param_{param}_disallowed_value")
                raise PolicyViolationError(
                    f"Parameter '{param}' value '{value}' is not in allowed_values.",
                    tool_name=tool_name,
                    reason=f"param_{param}_disallowed_value",
                )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _record_violation(self, tool_name: str, reason: str) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "reason": reason,
        }
        self.violation_log.append(entry)
        logger.warning("POLICY VIOLATION: tool=%s reason=%s", tool_name, reason)

    def get_violations(self) -> list[dict]:
        return list(self.violation_log)

    def clear_violations(self) -> None:
        self.violation_log.clear()

    # ------------------------------------------------------------------
    # LangChain callback hook (drop-in for BaseCallbackHandler)
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict,
        input_str: str,
        **kwargs: Any,
    ) -> None:
        """LangChain callback — intercepts tool execution before it starts."""
        tool_name = serialized.get("name", "unknown")
        try:
            tool_input = json.loads(input_str) if isinstance(input_str, str) else input_str
        except (json.JSONDecodeError, TypeError):
            tool_input = {"raw": input_str}
        self.check(tool_name, tool_input)
