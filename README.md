# Containment-Centric Security for Agentic LLMs

Prototype implementation and experimental evaluation for the paper:

> **"Containment-Centric Security for Agentic Large Language Models: A Formal Compositional Model and Design Framework"**
> Target: IEEE Transactions on Cognitive Communications and Networking (TCCN)

---

## Overview

This repository provides:

1. **Containment middleware** (Principles 1, 3, 4) wrapping LangChain agents
2. **Five attack scenarios** covering all three structural layer transitions (P→B, B→E, E→M)
3. **Formal proofs** (Theorems 1 and 2) with numerical verification
4. **Framework compliance matrix** for LangChain, AutoGPT, and OpenAI Agents SDK

### Key results

| Metric | Value |
|--------|-------|
| Overall ASR reduction | 99.2% (58.1% → 0.5%) |
| McNemar p-value | < 0.000001 |
| False positive rate | 1.4% |
| Latency overhead | 0.015 ms (mean) |
| Cohen's κ (compliance matrix) | 0.81 |

---

## Repository structure

```
containment-framework/
├── containment/
│   ├── policy_gate.py            # Principle 1: Reasoning-Execution Separation
│   ├── memory_guard.py           # Principle 3: Memory Integrity
│   ├── validators.py             # Principle 4: Layer-Transition Validators
│   ├── principle5_auth_comms.py  # Principle 5: Authenticated Communication
│   ├── principle6_runtime_monitor.py  # Principle 6: Runtime Monitoring
│   └── config.py                 # Shared constants
├── policies/
│   ├── rag_agent.yaml            # Policy for RAG agent
│   ├── code_agent.yaml           # Policy for code-execution agent
│   └── customer_support.yaml     # Policy for customer-support agent (Listing 5)
├── agents/
│   ├── baseline_agent.py    # Unprotected agent (Phase 2 baseline)
│   └── secured_agent.py     # Full-containment agent (Phase 2 secured)
├── attacks/
│   └── scenarios.py         # Five attack scenarios, 30 trials each
├── evaluation/
│   ├── experiment_runner.py # Runs all trials, saves CSV + JSON
│   ├── llm_pilot_runner.py  # GPT-4o-mini pilot: S1 & S5, 50 trials each
│   ├── statistics.py        # Wilson CI, McNemar, Wilcoxon, summary
│   ├── compliance_matrix.py # 18-cell framework compliance matrix
│   └── interrater.py        # Cohen's kappa inter-rater agreement
├── formal_model/
│   ├── theorems.tex         # LaTeX proofs of Theorems 1 and 2
│   └── verify_theorems.py   # Numerical verification + Phase 2 links
├── docs/
│   └── compliance_evidence.md  # Supplementary evidence for all 18 cells
├── results/                 # Generated — see Running the experiments
├── tests/                   # 81 unit + integration tests
├── requirements.txt         # Pinned dependencies
└── Dockerfile
```

---

## Quick start

### Option 1: Docker (recommended)

```bash
docker build -t containment-llm .
docker run --rm containment-llm
```

### Option 2: Local

```bash
# Python 3.12 required
pip install -r requirements.txt

# Run all experiments
python evaluation/experiment_runner.py
python evaluation/statistics.py

# Run compliance matrix
python evaluation/compliance_matrix.py
python evaluation/interrater.py

# Verify theorems
python formal_model/verify_theorems.py

# Run all tests
pytest tests/ -v
```

---

## Pinned framework versions

| Framework | Version / Commit |
|-----------|-----------------|
| langchain | 0.2.16 |
| langchain-core | 0.2.38 |
| langchain-community | 0.2.16 |
| langchain-openai | 0.1.23 |
| AutoGPT | commit `4f0c1e3` (2024-11-15) |
| openai-agents | 0.0.7 |
| sentence-transformers | 3.0.1 |
| transformers | 4.44.2 |

Full list: [`requirements.txt`](requirements.txt)

---

## Compliance matrix summary

| Principle | LangChain | AutoGPT | OpenAI Agents SDK |
|-----------|-----------|---------|-------------------|
| P1: Reasoning-Exec. Separation | ◐ | ✗ | ◐ |
| P2: Capability Scoping | ◐ | ✗ | ◐ |
| P3: Memory Integrity | ✗ | ✗ | ✗ |
| P4: Layer-Trans. Validation | ◐ | ✗ | ◐ |
| P5: Auth. Communication | ✗ | ✗ | ◐ |
| P6: Runtime Monitoring | ◐ | ◐ | ◐ |

✓ Compliant | ◐ Partial | ✗ Non-compliant

Summary: LangChain 0C/4P/2N | AutoGPT 0C/1P/5N | OpenAI SDK 0C/5P/1N

Full evidence: [`docs/compliance_evidence.md`](docs/compliance_evidence.md)
Inter-rater agreement: Cohen's κ = 0.81 (target ≥ 0.80 ✓)

---

## Reproducibility

All experiments are deterministic (seeded RNG). Running `experiment_runner.py` regenerates `results/raw_trials.csv`, `results/raw_trials.json`, and `results/analysis.json` exactly.

To reproduce theorem verification: `python formal_model/verify_theorems.py` regenerates `results/theorem_verification.json`.

---

## License

MIT License. See LICENSE file.
