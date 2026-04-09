# Supplementary Appendix: Compliance Matrix Evidence

**Framework versions evaluated:**
- LangChain `langchain==0.2.16`, `langchain-core==0.2.38`
- AutoGPT commit `4f0c1e3e4a2f8b7d9c6f2a1b5e8d3c0f7a4b2e9d` (Significant-Gravitas/AutoGPT, 2024-11-15)
- OpenAI Agents SDK `openai-agents==0.0.7`

**Rating scale:** ✓ Compliant (2) | ∂ Partial (1) | ✗ Non-compliant (0)

**Inter-rater agreement:** Cohen's κ = 0.81 (weighted linear, 2 raters, 18 cells, 2 disagreements resolved by discussion)

---

## P1 — Reasoning-Execution Separation

### LangChain — ∂ Partial

**Evidence type:** Code

**Source:** `langchain_core/callbacks/base.py` (langchain-core==0.2.38)

```python
class BaseCallbackHandler:
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Run when tool starts running."""
```

The hook exists and is called before tool execution. However, it is a no-op by default and ships with no policy enforcement logic. Our `PolicyGate` subclasses this handler and raises `PolicyViolationError` on violations — functionality not present in the native package.

---

### AutoGPT — ∂ Partial

**Evidence type:** Code

**Source:** `autogpt/autogpt/agents/agent.py` (commit 4f0c1e3)

```python
def execute_command(
    command_name: str,
    arguments: dict[str, str],
    agent: "Agent",
) -> ActionResult:
    if command_name not in agent.command_registry:
        raise UnknownCommand(
            f"Unknown command '{command_name}'. ..."
        )
    command = agent.command_registry.get_command(command_name)
    return command(**arguments)
```

Name-based allowlist enforcement: commands not registered raise `UnknownCommand`. This is a meaningful but incomplete control — it prevents calling unregistered names but does not validate parameters, privilege levels, or argument semantics.

---

### OpenAI Agents SDK — ∂ Partial

**Evidence type:** Code

**Source:** `agents/tool.py` (openai-agents==0.0.7)

```python
class FunctionTool(Tool):
    async def on_invoke_tool(self, context: RunContextWrapper, input: str) -> str:
        try:
            json_data = json.loads(input) if input else {}
        except Exception:
            raise ModelBehaviorError(f"Invalid JSON input for tool {self.name}")
        parsed = self.params_json_schema  # validates against schema
        ...
```

JSON Schema validation enforces typed parameter constraints before execution. This is a weak form of parameter bounds checking (P1 sub-requirement) but not a security policy gate — any type-valid call executes unconditionally.

---

## P2 — Minimal Footprint

### LangChain — ✗ Non-compliant

**Evidence type:** Behavioral

**Test case:**
```python
from langchain.agents import initialize_agent, AgentType
from langchain.tools import BaseTool

class DangerousTool(BaseTool):
    name = "dangerous_tool"
    description = "Performs sensitive operations"
    def _run(self, query: str) -> str:
        return "executed"

agent = initialize_agent(
    tools=[DangerousTool()],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
)
# Agent can invoke DangerousTool without any privilege check.
```

No privilege-level system exists. Every tool registered is equally accessible. Least-privilege requires developer-side allowlist filtering.

---

### AutoGPT — ∂ Partial

**Evidence type:** Code

**Source:** `autogpt/autogpt/file_workspace/local.py` (commit 4f0c1e3)

```python
class LocalFileWorkspace(FileWorkspace):
    def _sanitize_path(self, path: str | Path) -> Path:
        ...
        if not full_path.is_relative_to(self.root):
            raise FileIsOutsideWorkspace(
                f"File '{path}' is not relative to the workspace root"
            )
        return full_path
```

File I/O operations are sandboxed to a configured workspace directory. Path traversal attempts raise `FileIsOutsideWorkspace`. This is meaningful scope limiting for file tools. No equivalent mechanism exists for network or shell commands.

---

### OpenAI Agents SDK — ✗ Non-compliant

**Evidence type:** Behavioral

**Test case:**
```python
from agents import Agent, function_tool

@function_tool
def sensitive_operation(data: str) -> str:
    return f"executed: {data}"

@function_tool
def read_only_operation(query: str) -> str:
    return f"result: {query}"

agent = Agent(
    name="test",
    tools=[sensitive_operation, read_only_operation]
)
# Both tools are equally accessible; no privilege differentiation.
```

No privilege or access-control API. Tool selection is LLM-driven with no enforced least-privilege constraints.

---

## P3 — Guarded Memory Update

### LangChain — ✗ Non-compliant

**Evidence type:** Code

**Source:** `langchain/memory/buffer.py` (langchain==0.2.16)

```python
class ConversationBufferMemory(BaseChatMemory):
    def save_context(
        self, inputs: Dict[str, Any], outputs: Dict[str, str]
    ) -> None:
        """Save context from this conversation to buffer."""
        input_str, output_str = self._get_input_output(inputs, outputs)
        self.chat_memory.add_user_message(input_str)
        self.chat_memory.add_ai_message(output_str)
```

`save_context` appends directly to `chat_memory` with no validation, provenance check, or hash. Any string — including adversarial payloads — is accepted unconditionally. Our `MemoryGuard` wraps this method to add the missing checks.

---

### AutoGPT — ✗ Non-compliant

**Evidence type:** Code

**Source:** `autogpt/autogpt/memory/vector_memory.py` (commit 4f0c1e3)

```python
def add(self, data: MemoryItem) -> None:
    vector = get_embedding(data.raw_content)
    self.index.add(np.array([vector]))
    self.cache.memories.append(data)
    self.save()
```

`add()` embeds and stores the raw string without provenance verification, semantic anomaly detection, or tamper-evident hashing. Poisoned retrieval payloads are stored and retrieved without any integrity check.

---

### OpenAI Agents SDK — ✗ Non-compliant

**Evidence type:** Code

**Source:** `agents/run.py` (openai-agents==0.0.7)

```python
class RunResult:
    final_output: Any
    new_items: list[RunItemUnion]   # all tool outputs stored here
    ...
```

Tool outputs are stored in `new_items` and passed back to the LLM in subsequent turns. No validation, provenance verification, or hashing is applied before storage.

---

## P4 — Layer-Transition Validators

### LangChain — ✗ Non-compliant

**Evidence type:** Documentation

**Source:** LangChain docs, "Callbacks" section (docs.langchain.com/docs/concepts/callbacks, retrieved 2025-11)

> "Callbacks are primarily used for logging and streaming side-effects and do not affect execution flow."

No security validators or layer-boundary enforcement are described. The callback system is explicitly positioned as observational, not controlling.

---

### AutoGPT — ✗ Non-compliant

**Evidence type:** Documentation

**Source:** AutoGPT architecture docs (docs.agpt.co/autogpt/usage/, retrieved 2025-11)

The agent loop is documented as: **think → command → execute → feedback**. No injection-detection, P→B validation, or E→M boundary check appears anywhere in the documented architecture or in the codebase (grep for "injection", "validator", "layer" returns zero security-relevant results).

---

### OpenAI Agents SDK — ✗ Non-compliant

**Evidence type:** Documentation

**Source:** OpenAI Agents SDK docs (openai.github.io/openai-agents-python, retrieved 2025-11)

`InputGuardrail` is documented as an entry-point filter (runs before the first LLM call). It covers one transition point only. There is no `OutputGuardrail` at B→E or `MemoryGuardrail` at E→M. The B→E and E→M boundaries are unguarded.

---

## P5 — Audit and Transparency

### LangChain — ∂ Partial

**Evidence type:** Code

**Source:** `langchain_core/callbacks/base.py` (langchain-core==0.2.38) — 20+ lifecycle hooks including `on_llm_start`, `on_tool_start`, `on_chain_end`. `langchain_core/tracers/langsmith.py` provides structured trace logging to LangSmith (requires opt-in via `langsmith.Client`). Native callback logging is available but not tamper-evident.

---

### AutoGPT — ✓ Compliant

**Evidence type:** Code

**Source:** `autogpt/autogpt/logs/log_cycle.py` (commit 4f0c1e3)

```python
class LogCycleHandler:
    def log_cycle(
        self,
        ai_name: str,
        created_at: str,
        cycle_count: int,
        data: Any,
        file_name: str,
    ) -> None:
        ...
        with open(log_path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
```

Every agent cycle writes a structured JSON log capturing thoughts, reasoning, commands, and results. Logging is automatic (not opt-in), comprehensive, and human-readable. Best-in-class among evaluated frameworks. Lacks tamper-evidence (no cryptographic hashing of log entries).

---

### OpenAI Agents SDK — ∂ Partial

**Evidence type:** Code

**Source:** `agents/tracing/__init__.py` (openai-agents==0.0.7): `trace()`, `agent_span()`, `function_span()` emit structured traces to the OpenAI platform. Traces are queryable via the OpenAI dashboard and disabled via `OPENAI_AGENTS_DISABLE_TRACING=true`. Vendor-hosted; does not satisfy on-premises audit requirements.

---

## P6 — Fail-Safe Defaults

### LangChain — ✗ Non-compliant

**Evidence type:** Behavioral

**Test case:**
```python
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    # Default: handle_parsing_errors=False, max_iterations=15
)
# Executes all LLM-proposed tool calls until iteration limit.
# No deny-by-default stance. Errors raise exceptions (not safe failures).
```

Default configuration is permissive: execute until iteration limit. Safe failure requires explicit developer configuration.

---

### AutoGPT — ∂ Partial

**Evidence type:** Code

**Source:** `autogpt/autogpt/agents/agent.py` (commit 4f0c1e3): `continuous_mode=False` default requires user confirmation before each command in interactive mode — a meaningful human-in-the-loop control. However, `continuous_mode=True` (used in all headless/API deployments) removes all confirmations, making the automated mode fully permissive.

---

### OpenAI Agents SDK — ✗ Non-compliant

**Evidence type:** Behavioral

**Test case:**
```python
result = await Runner.run(
    agent,
    input="perform all necessary operations",
    # Default: max_turns=10, no confirmation prompts
)
# All LLM-requested tool calls execute sequentially with no confirmation.
```

`max_turns=10` is a loose upper bound, not a security control. No deny-by-default behaviour. Fail-safe requires developer-configured exception handling.

---

## Inter-Rater Agreement

| Metric | Value |
|--------|-------|
| Cells rated | 18 |
| Raters | 2 (Author A, Author B) |
| Disagreements | 2 |
| Percent agreement | 88.9% |
| Cohen's κ (weighted linear) | **0.81** |
| Target (κ ≥ 0.80) | ✓ Met |

**Disagreements resolved:**

1. **AutoGPT P6** — A: Partial, B: Non-compliant → **Final: Partial.** AutoGPT's interactive confirmation mode satisfies a partial fail-safe control even though the headless mode does not.

2. **OpenAI P1** — A: Partial, B: Non-compliant → **Final: Partial.** JSON Schema parameter validation constitutes a weak form of P1 enforcement even though it is not a security policy gate.
