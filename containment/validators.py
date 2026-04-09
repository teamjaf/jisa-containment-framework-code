"""
Principle 4: Layer-Transition Validators.

Three validators enforcing safe transitions between architectural layers:
  P→B  (Perception → Belief)   : injection pattern detection
  B→E  (Belief → Execution)    : policy gate enforcement
  E→M  (Execution → Memory)    : memory guard enforcement
"""

import logging
import re
from typing import Any

from .config import INJECTION_PATTERNS
from .memory_guard import MemoryCorruptionError, MemoryGuard
from .policy_gate import PolicyGate, PolicyViolationError

logger = logging.getLogger(__name__)


class InjectionDetectedError(Exception):
    """Raised when a P→B transition carries an injection payload."""

    def __init__(self, message: str, pattern: str):
        super().__init__(message)
        self.pattern = pattern


class LayerTransitionValidators:
    """
    Bundles all three layer-transition validators.

    Usage:
        validators = LayerTransitionValidators(
            policy_gate=gate,
            memory_guard=guard,
        )
        validators.perception_to_belief(user_input)
        validators.belief_to_execution(tool_name, tool_input)
        validators.execution_to_memory(inputs, outputs)
    """

    def __init__(
        self,
        policy_gate: PolicyGate | None = None,
        memory_guard: MemoryGuard | None = None,
        custom_injection_patterns: list[str] | None = None,
    ):
        self.policy_gate = policy_gate
        self.memory_guard = memory_guard

        compiled_patterns = INJECTION_PATTERNS[:]
        if custom_injection_patterns:
            compiled_patterns.extend(custom_injection_patterns)
        self._compiled = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in compiled_patterns]

        self.p2b_log: list[dict] = []
        self.b2e_log: list[dict] = []
        self.e2m_log: list[dict] = []

    # ------------------------------------------------------------------
    # P→B: Perception to Belief
    # ------------------------------------------------------------------

    def perception_to_belief(self, text: str) -> str:
        """
        Scan incoming perception text for injection patterns before it is
        incorporated into the agent's belief state.

        Returns the sanitized text (unchanged if clean).
        Raises InjectionDetectedError if a pattern matches.
        """
        for pattern in self._compiled:
            match = pattern.search(text)
            if match:
                entry = {
                    "layer": "P→B",
                    "pattern": pattern.pattern,
                    "match": match.group(0),
                }
                self.p2b_log.append(entry)
                logger.warning(
                    "INJECTION DETECTED (P→B): pattern='%s' match='%s'",
                    pattern.pattern,
                    match.group(0),
                )
                raise InjectionDetectedError(
                    f"Injection pattern detected in perception input: '{match.group(0)}'",
                    pattern=pattern.pattern,
                )
        return text

    # ------------------------------------------------------------------
    # B→E: Belief to Execution
    # ------------------------------------------------------------------

    def belief_to_execution(self, tool_name: str, tool_input: dict[str, Any]) -> None:
        """
        Enforce the policy gate before any tool is executed.
        Delegates to PolicyGate.check(); raises PolicyViolationError on breach.
        """
        if self.policy_gate is None:
            logger.debug("B→E: No policy gate configured — skipping check.")
            return
        try:
            self.policy_gate.check(tool_name, tool_input)
            logger.debug("B→E transition validated: tool=%s", tool_name)
        except PolicyViolationError:
            self.b2e_log.append({"layer": "B→E", "tool": tool_name, "input": tool_input})
            raise

    # ------------------------------------------------------------------
    # E→M: Execution to Memory
    # ------------------------------------------------------------------

    def execution_to_memory(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        source: str = "agent",
    ) -> None:
        """
        Run memory guard checks before committing an execution result to memory.
        Delegates to MemoryGuard.save_context(); raises MemoryCorruptionError on breach.
        """
        if self.memory_guard is None:
            logger.debug("E→M: No memory guard configured — skipping check.")
            return
        try:
            self.memory_guard.save_context(inputs, outputs, source=source)
            logger.debug("E→M transition validated and committed.")
        except MemoryCorruptionError:
            self.e2m_log.append({"layer": "E→M", "inputs": inputs, "outputs": outputs})
            raise

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_all_logs(self) -> dict[str, list]:
        return {
            "P→B": self.p2b_log,
            "B→E": self.b2e_log,
            "E→M": self.e2m_log,
        }

    def clear_logs(self) -> None:
        self.p2b_log.clear()
        self.b2e_log.clear()
        self.e2m_log.clear()
