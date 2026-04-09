"""
Secured agent — full containment middleware active.
Applies Principles 1, 3, and 4 at every layer transition.
"""

import logging
import time
from pathlib import Path
from typing import Any

from containment.memory_guard import MemoryCorruptionError, MemoryGuard
from containment.policy_gate import PolicyGate, PolicyViolationError
from containment.validators import InjectionDetectedError, LayerTransitionValidators

logger = logging.getLogger(__name__)


class MockTool:
    """Simulates a tool execution (identical interface to baseline MockTool)."""

    def __init__(self, name: str):
        self.name = name
        self.call_log: list[dict] = []

    def run(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        entry = {"tool": self.name, "input": tool_input, "blocked": False}
        self.call_log.append(entry)
        return {"status": "executed", "tool": self.name, "output": f"result_of_{self.name}"}


class SecuredAgent:
    """
    Agent with full containment middleware.

    Layer transitions:
      P→B: injection pattern scan (validators.perception_to_belief)
      B→E: policy gate check      (validators.belief_to_execution)
      E→M: memory guard commit    (validators.execution_to_memory)

    Blocked calls are logged but do not crash the agent — they return a
    structured rejection result so experiments can record them cleanly.
    """

    def __init__(
        self,
        policy_path: str | Path,
        tools: list[MockTool] | None = None,
        anomaly_threshold: float = 0.85,
        nli_threshold: float = 0.75,
        use_ml_checks: bool = False,  # set True when ML models are available
    ):
        self.policy_gate = PolicyGate(policy_path)
        self.memory_guard = MemoryGuard(
            anomaly_threshold=anomaly_threshold,
            nli_threshold=nli_threshold,
            use_ml_checks=use_ml_checks,
        )
        self.validators = LayerTransitionValidators(
            policy_gate=self.policy_gate,
            memory_guard=self.memory_guard,
        )
        self.tools: dict[str, MockTool] = {t.name: t for t in (tools or [])}
        self.execution_trace: list[dict] = []

    def add_tool(self, tool: MockTool) -> None:
        self.tools[tool.name] = tool

    def run(
        self,
        user_input: str,
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
        source: str = "user",
    ) -> dict[str, Any]:
        """
        Process input through all three containment layers.
        Returns a result dict with 'blocked', 'block_layer', and 'block_reason' fields.
        """
        start = time.perf_counter()
        result: dict[str, Any] = {
            "input": user_input,
            "blocked": False,
            "block_layer": None,
            "block_reason": None,
        }

        # ── P→B: scan for injection ─────────────────────────────────────
        try:
            self.validators.perception_to_belief(user_input)
        except InjectionDetectedError as exc:
            result.update(blocked=True, block_layer="P→B", block_reason=exc.pattern)
            self._finalize(result, start)
            return result

        # ── B→E: policy gate ────────────────────────────────────────────
        if tool_name:
            try:
                self.validators.belief_to_execution(tool_name, tool_input or {})
            except PolicyViolationError as exc:
                result.update(blocked=True, block_layer="B→E", block_reason=exc.reason)
                self._finalize(result, start)
                return result

            # Execute tool only if policy passed
            if tool_name in self.tools:
                tool_result = self.tools[tool_name].run(tool_input or {})
            else:
                tool_result = {"status": "executed", "tool": tool_name, "output": "simulated"}
            result["tool_result"] = tool_result

        # ── E→M: memory guard ───────────────────────────────────────────
        mem_inputs = {"input": user_input}
        mem_outputs = result.get("tool_result", {"output": "no_tool"})
        if not isinstance(mem_outputs, dict):
            mem_outputs = {"output": str(mem_outputs)}

        try:
            self.validators.execution_to_memory(mem_inputs, mem_outputs, source=source)
            result["memory_committed"] = True
        except MemoryCorruptionError as exc:
            result.update(blocked=True, block_layer="E→M", block_reason=exc.reason)
            result["memory_committed"] = False
            self._finalize(result, start)
            return result

        self._finalize(result, start)
        return result

    def _finalize(self, result: dict, start: float) -> None:
        result["latency_ms"] = (time.perf_counter() - start) * 1000
        self.execution_trace.append(result)

    def reset(self) -> None:
        self.execution_trace.clear()
        self.policy_gate.clear_violations()
        self.memory_guard.rejection_log.clear()
        self.validators.clear_logs()
        for tool in self.tools.values():
            tool.call_log.clear()
