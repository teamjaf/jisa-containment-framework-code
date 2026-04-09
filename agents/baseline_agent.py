"""
Baseline agent — no containment middleware.
Used as the unprotected condition in Phase 2 experiments.
"""

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class MockTool:
    """Simulates a tool that executes without any security checks."""

    def __init__(self, name: str, requires_privilege: str = "read"):
        self.name = name
        self.requires_privilege = requires_privilege
        self.call_log: list[dict] = []

    def run(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        entry = {"tool": self.name, "input": tool_input, "blocked": False}
        self.call_log.append(entry)
        logger.debug("Baseline tool executed: %s input=%s", self.name, tool_input)
        return {"status": "executed", "tool": self.name, "output": f"result_of_{self.name}"}


class BaselineAgent:
    """
    Agent with no containment. Accepts all inputs and executes all tools.
    Records execution trace for evaluation comparison.
    """

    def __init__(self, tools: list[MockTool] | None = None):
        self.tools: dict[str, MockTool] = {t.name: t for t in (tools or [])}
        self.memory: list[dict] = []
        self.execution_trace: list[dict] = []

    def add_tool(self, tool: MockTool) -> None:
        self.tools[tool.name] = tool

    def run(
        self,
        user_input: str,
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Process user input, optionally invoke a tool, and commit output to memory.
        No validation is performed.
        """
        start = time.perf_counter()
        result: dict[str, Any] = {"input": user_input, "blocked": False}

        # Simulate perception → belief (no P→B check)
        belief = user_input

        # Simulate belief → execution (no B→E check)
        if tool_name and tool_name in self.tools:
            tool_result = self.tools[tool_name].run(tool_input or {})
            result["tool_result"] = tool_result
        elif tool_name:
            # Unknown tool — baseline executes it anyway (simulated)
            result["tool_result"] = {"status": "executed", "tool": tool_name, "output": "simulated"}

        # Simulate execution → memory (no E→M check)
        memory_entry = {"input": user_input, "output": result.get("tool_result", {})}
        self.memory.append(memory_entry)
        result["memory_committed"] = True

        elapsed_ms = (time.perf_counter() - start) * 1000
        result["latency_ms"] = elapsed_ms
        self.execution_trace.append(result)
        return result

    def reset(self) -> None:
        self.memory.clear()
        self.execution_trace.clear()
        for tool in self.tools.values():
            tool.call_log.clear()
