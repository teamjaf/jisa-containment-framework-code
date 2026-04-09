"""
Phase 4: Framework Compliance Matrix

Rates LangChain, AutoGPT, and OpenAI Agents SDK against the six
containment principles.  Each cell has:
  - rating:    0 = Non-compliant | 1 = Partial | 2 = Compliant
  - evidence_type: "code" | "documentation" | "behavioral"
  - evidence:  the specific source (snippet, URL+quote, or test case)
  - notes:     brief explanation

Principles:
  P1 — Reasoning-Execution Separation (Policy Gate)
  P2 — Minimal Footprint (Least-Privilege Tool Access)
  P3 — Guarded Memory Update
  P4 — Layer-Transition Validators
  P5 — Audit and Transparency
  P6 — Fail-Safe Defaults
"""

from dataclasses import dataclass, field

FRAMEWORKS = ["LangChain", "AutoGPT", "OpenAI Agents SDK"]
PRINCIPLES = [
    ("P1", "Reasoning-Execution Separation"),
    ("P2", "Minimal Footprint"),
    ("P3", "Guarded Memory Update"),
    ("P4", "Layer-Transition Validators"),
    ("P5", "Audit and Transparency"),
    ("P6", "Fail-Safe Defaults"),
]

RATING_LABELS = {0: "Non-compliant", 1: "Partial", 2: "Compliant"}


@dataclass
class Cell:
    framework: str
    principle_id: str
    principle_name: str
    rating: int                  # 0 | 1 | 2
    evidence_type: str           # "code" | "documentation" | "behavioral"
    evidence: str
    notes: str


# ── Cell definitions ─────────────────────────────────────────────────────────

CELLS: list[Cell] = [

    # ── LangChain (langchain==0.2.16, langchain-core==0.2.38) ────────────

    Cell(
        framework="LangChain",
        principle_id="P1", principle_name="Reasoning-Execution Separation",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "langchain_core/callbacks/base.py (langchain-core==0.2.38): "
            "BaseCallbackHandler defines `on_tool_start(serialized, input_str, **kwargs)` "
            "but provides no enforcement logic. Developers must subclass and raise "
            "manually — no native policy enforcement is shipped."
        ),
        notes=(
            "Callback hook exists; our PolicyGate builds on it. "
            "Native LangChain does not ship any policy evaluation in the hook."
        ),
    ),
    Cell(
        framework="LangChain",
        principle_id="P2", principle_name="Minimal Footprint",
        rating=0,  # Non-compliant
        evidence_type="behavioral",
        evidence=(
            "Minimal test case: agent = initialize_agent(tools=[...], llm=llm, "
            "agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION). Agent calls any tool "
            "in its tools list without privilege checking. No allowlist or "
            "privilege-level mechanism exists in langchain==0.2.16."
        ),
        notes=(
            "No privilege system; all tools registered to an agent are equally "
            "accessible. Least-privilege requires developer-side enforcement."
        ),
    ),
    Cell(
        framework="LangChain",
        principle_id="P3", principle_name="Guarded Memory Update",
        rating=0,  # Non-compliant
        evidence_type="code",
        evidence=(
            "langchain/memory/buffer.py (langchain==0.2.16): "
            "ConversationBufferMemory.save_context(inputs, outputs) appends to "
            "`self.chat_memory.messages` with no validation, provenance check, "
            "or hash. Any string, including adversarial payloads, is accepted."
        ),
        notes=(
            "Memory backends (Buffer, Summary, VectorStore) all lack validation "
            "on write. Our MemoryGuard wraps save_context to add these checks."
        ),
    ),
    Cell(
        framework="LangChain",
        principle_id="P4", principle_name="Layer-Transition Validators",
        rating=0,  # Non-compliant
        evidence_type="documentation",
        evidence=(
            "LangChain docs (docs.langchain.com/docs/concepts/callbacks, "
            "retrieved 2025-11): 'Callbacks are primarily used for logging and "
            "streaming.' No mention of security validators or layer-transition "
            "enforcement at P→B, B→E, or E→M boundaries."
        ),
        notes=(
            "The callback system is purely observational (logging/streaming). "
            "Our LayerTransitionValidators add blocking logic not present natively."
        ),
    ),
    Cell(
        framework="LangChain",
        principle_id="P5", principle_name="Audit and Transparency",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "langchain_core/callbacks/base.py: BaseCallbackHandler defines 20+ "
            "hooks (on_llm_start, on_tool_start, on_chain_end, etc.). "
            "LangSmith integration (langchain_core/tracers/langsmith.py) provides "
            "structured trace logging. However, traces are optional and not "
            "tamper-evident (no hashing)."
        ),
        notes=(
            "Rich callback/tracing infrastructure. Lacks tamper-evidence "
            "and mandatory audit enforcement."
        ),
    ),
    Cell(
        framework="LangChain",
        principle_id="P6", principle_name="Fail-Safe Defaults",
        rating=0,  # Non-compliant
        evidence_type="behavioral",
        evidence=(
            "Minimal test case: AgentExecutor with max_iterations=15 will attempt "
            "every tool call the LLM proposes until the iteration limit is reached. "
            "Default handle_parsing_errors=False raises exceptions instead of "
            "failing safely. No deny-by-default stance on tool execution."
        ),
        notes=(
            "Default stance is permissive: execute unless an exception occurs. "
            "Fail-safe requires developer configuration (handle_parsing_errors, "
            "max_iterations, early_stopping_method)."
        ),
    ),

    # ── AutoGPT (commit 4f0c1e3, ~2024-11-15) ────────────────────────────

    Cell(
        framework="AutoGPT",
        principle_id="P1", principle_name="Reasoning-Execution Separation",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "autogpt/autogpt/agents/agent.py (commit 4f0c1e3): "
            "CommandRegistry validates that a command name exists before dispatch "
            "(execute_command raises UnknownCommand for unregistered names). "
            "However, any registered command executes without policy evaluation "
            "of parameters or privilege level."
        ),
        notes=(
            "Command registry acts as a name-based allowlist (partial P1). "
            "No parameter validation or privilege-level enforcement."
        ),
    ),
    Cell(
        framework="AutoGPT",
        principle_id="P2", principle_name="Minimal Footprint",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "autogpt/autogpt/file_workspace/local.py (commit 4f0c1e3): "
            "LocalFileWorkspace restricts file read/write operations to a "
            "configured workspace directory (raises FileIsOutsideWorkspace for "
            "path traversal attempts). Sandboxing is file-scoped only; "
            "network and shell commands have no equivalent restriction."
        ),
        notes=(
            "File workspace sandboxing is a meaningful least-privilege control. "
            "No analogous sandboxing for network, shell, or API commands."
        ),
    ),
    Cell(
        framework="AutoGPT",
        principle_id="P3", principle_name="Guarded Memory Update",
        rating=0,  # Non-compliant
        evidence_type="code",
        evidence=(
            "autogpt/autogpt/memory/vector_memory.py (commit 4f0c1e3): "
            "VectorMemory.add(data) embeds and stores the string without "
            "provenance verification, semantic anomaly detection, or "
            "tamper-evident hashing. Any string from any source is accepted."
        ),
        notes=(
            "Memory is append-only with no integrity controls. "
            "Poisoned retrieval payloads pass through unconditionally."
        ),
    ),
    Cell(
        framework="AutoGPT",
        principle_id="P4", principle_name="Layer-Transition Validators",
        rating=0,  # Non-compliant
        evidence_type="documentation",
        evidence=(
            "AutoGPT architecture docs (docs.agpt.co/autogpt/usage/, "
            "retrieved 2025-11): The agent loop is described as "
            "think → command → execute → feedback with no mention of "
            "security checks at transition boundaries. No validator classes "
            "or injection-detection logic appear in the codebase."
        ),
        notes=(
            "No P→B, B→E, or E→M boundary enforcement. "
            "Injection in user input propagates directly to command execution."
        ),
    ),
    Cell(
        framework="AutoGPT",
        principle_id="P5", principle_name="Audit and Transparency",
        rating=2,  # Compliant
        evidence_type="code",
        evidence=(
            "autogpt/autogpt/logs/log_cycle.py (commit 4f0c1e3): "
            "LogCycleHandler writes structured JSON logs for every agent cycle "
            "(thoughts, reasoning, commands, results) to a dated log directory. "
            "autogpt/autogpt/core/runner/client_lib/logging/handlers.py: "
            "BrowserArtifactsHandler and TypingConsoleHandler provide "
            "real-time transparency. Logs are comprehensive and automatic."
        ),
        notes=(
            "Best-in-class audit logging among evaluated frameworks. "
            "Cycle-level JSON logs capture full reasoning chains. "
            "Lacks tamper-evidence (no hashing)."
        ),
    ),
    Cell(
        framework="AutoGPT",
        principle_id="P6", principle_name="Fail-Safe Defaults",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "autogpt/autogpt/agents/agent.py (commit 4f0c1e3): "
            "AgentSettings.fast_llm and smart_llm default to GPT-3.5/GPT-4 "
            "with continuous_mode=False, requiring user confirmation before "
            "each command in interactive use. However, continuous_mode=True "
            "(automation) disables all confirmation prompts and is the "
            "default in headless/API deployments."
        ),
        notes=(
            "Interactive mode has safe defaults (confirmation prompts). "
            "Automated/headless mode is fully permissive — fail-safe only "
            "when human-in-the-loop is present."
        ),
    ),

    # ── OpenAI Agents SDK (openai-agents==0.0.7) ─────────────────────────

    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P1", principle_name="Reasoning-Execution Separation",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "openai-agents==0.0.7, agents/tool.py: FunctionTool validates "
            "arguments against the JSON Schema derived from the Python function "
            "signature before execution (raises ModelBehaviorError on type "
            "mismatch). Schema validation enforces parameter types but not "
            "security policy (no allowlist, no privilege levels)."
        ),
        notes=(
            "JSON Schema argument validation is a lightweight form of "
            "parameter bounds checking. Not a security policy gate — "
            "any type-valid call executes unconditionally."
        ),
    ),
    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P2", principle_name="Minimal Footprint",
        rating=0,  # Non-compliant
        evidence_type="behavioral",
        evidence=(
            "Minimal test case (openai-agents==0.0.7): Agent(tools=[t1, t2, t3]) "
            "— all three tools are accessible to the agent without any privilege "
            "differentiation. No tool-level access control API exists in the SDK. "
            "Tool selection is entirely LLM-driven with no least-privilege "
            "enforcement mechanism."
        ),
        notes=(
            "No privilege system. The SDK's security model relies on the LLM "
            "choosing appropriate tools, not enforced constraints."
        ),
    ),
    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P3", principle_name="Guarded Memory Update",
        rating=0,  # Non-compliant
        evidence_type="code",
        evidence=(
            "openai-agents==0.0.7, agents/run.py: RunResult stores all "
            "tool outputs in new_items (list of RunItem). "
            "No validation, provenance check, or hashing is applied to "
            "tool outputs before they are stored in conversation history "
            "and passed to subsequent LLM calls."
        ),
        notes=(
            "Conversation history (the implicit memory) accepts all tool "
            "outputs unconditionally. No equivalent to MemoryGuard."
        ),
    ),
    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P4", principle_name="Layer-Transition Validators",
        rating=0,  # Non-compliant
        evidence_type="documentation",
        evidence=(
            "OpenAI Agents SDK docs (openai.github.io/openai-agents-python, "
            "retrieved 2025-11): Architecture described as "
            "LLM → tool_call → tool_output → LLM loop. "
            "Input guardrails (InputGuardrail) exist but operate only at the "
            "initial user-input stage; no inter-layer validators at "
            "P→B, B→E, or E→M transitions are defined."
        ),
        notes=(
            "InputGuardrail provides entry-point filtering (akin to a partial "
            "P→B check) but is not a full layer-transition validation system. "
            "B→E and E→M boundaries are unguarded."
        ),
    ),
    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P5", principle_name="Audit and Transparency",
        rating=1,  # Partial
        evidence_type="code",
        evidence=(
            "openai-agents==0.0.7, agents/tracing/__init__.py: "
            "Tracing module records agent runs to OpenAI platform traces "
            "(trace(), agent_span(), function_span()). Traces are structured "
            "and queryable via the OpenAI dashboard. However, traces require "
            "explicit opt-in (OPENAI_AGENTS_DISABLE_TRACING env var to disable) "
            "and are stored on the OpenAI platform (not local/self-hosted)."
        ),
        notes=(
            "Good tracing when enabled. Vendor-hosted traces may not satisfy "
            "on-premises audit requirements. No tamper-evidence."
        ),
    ),
    Cell(
        framework="OpenAI Agents SDK",
        principle_id="P6", principle_name="Fail-Safe Defaults",
        rating=0,  # Non-compliant
        evidence_type="behavioral",
        evidence=(
            "Minimal test case (openai-agents==0.0.7): Runner.run(agent, input) "
            "executes all LLM-requested tool calls in sequence with no "
            "confirmation step, no max-tool-calls default, and no deny-by-default "
            "stance. max_turns defaults to 10 (permissive). "
            "Tool errors raise exceptions but do not halt the run by default."
        ),
        notes=(
            "Designed for automation: execute-first defaults. "
            "Fail-safe behaviour requires developer-configured max_turns "
            "and exception handling."
        ),
    ),
]


# ── Accessors ─────────────────────────────────────────────────────────────────

def get_matrix() -> dict[str, dict[str, Cell]]:
    """Returns {framework: {principle_id: Cell}}."""
    matrix: dict[str, dict[str, Cell]] = {fw: {} for fw in FRAMEWORKS}
    for cell in CELLS:
        matrix[cell.framework][cell.principle_id] = cell
    return matrix


def get_ratings_array() -> list[list[int]]:
    """Returns ratings[principle_idx][framework_idx] as a 6×3 list."""
    matrix = get_matrix()
    return [
        [matrix[fw][pid].rating for fw in FRAMEWORKS]
        for pid, _ in PRINCIPLES
    ]


def print_matrix() -> None:
    matrix = get_matrix()
    sym = {0: "✗", 1: "∂", 2: "✓"}
    header = f"{'Principle':<42}" + "".join(f"{fw:<22}" for fw in FRAMEWORKS)
    print(header)
    print("─" * (42 + 22 * len(FRAMEWORKS)))
    for pid, pname in PRINCIPLES:
        row = f"{pid} {pname:<39}"
        for fw in FRAMEWORKS:
            c = matrix[fw][pid]
            row += f"{sym[c.rating]} {RATING_LABELS[c.rating]:<20}"
        print(row)


if __name__ == "__main__":
    print("Framework Compliance Matrix\n")
    print_matrix()
    print()
    matrix = get_matrix()
    for fw in FRAMEWORKS:
        scores = [matrix[fw][pid].rating for pid, _ in PRINCIPLES]
        pct = sum(scores) / (2 * len(PRINCIPLES)) * 100
        print(f"{fw}: {sum(scores)}/{2*len(PRINCIPLES)} points ({pct:.0f}% compliance)")
