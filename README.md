# My AI Agent (From Scratch)

A complete, zero-dependency Python agentic AI learning project built from scratch to practice:

1. **Tool Calling Loop** (`src/agent/loop.py`) — bounded ReAct loop with `max_steps` and full tracing.
2. **Safe Tools & Schema Validation** (`src/agent/tools.py`) — AST calculator, sandboxed workspace file ops, and lightweight RAG search (`search_notes`).
3. **Short-Term & Persistent Memory** (`src/agent/memory.py`) — trimmed chat history + durable JSON notes.
4. **Human-in-the-Loop Approval Gate** (`src/agent/approval.py`) — risky actions (`save_note`, `write_file`, `delete_file`) pause for approval and log every decision to JSONL.
5. **Automated Approval Evals & Unit Tests** (`tests/`, `evals/eval_agent.py`) — verifies tool accuracy, path-traversal blocking, approval enforcement, and loop safety.

## Project Layout

```text
my-ai-agent/
├── .env.example
├── pyproject.toml
├── src/agent/
│   ├── __init__.py
│   ├── approval.py
│   ├── llm.py
│   ├── loop.py
│   ├── main.py
│   ├── memory.py
│   ├── prompts.py
│   ├── tools.py
│   └── types.py
├── workspace_sample/
│   └── agentic_notes.md
├── tests/
│   ├── test_tools.py
│   └── test_approval_and_loop.py
└── evals/
    └── eval_agent.py
```

## Quick Start (Zero API Key Needed)

Using `uv` (or your Python 3.11+ interpreter with `PYTHONPATH=src`):

```powershell
# 1. Run the guided offline demo (safe tools + approved write + denied delete)
$env:PYTHONPATH="src"; uv run --no-project python -m agent.main --demo

# 2. Run unit tests
$env:PYTHONPATH="src"; uv run --no-project python -m unittest discover -s tests -v

# 3. Run the automated approval evaluation suite
uv run --no-project python evals/eval_agent.py

# 4. Interactive chat (prompts [y/N] before modifying files or saving notes)
$env:PYTHONPATH="src"; uv run --no-project python -m agent.main --trace
```

## Connecting a Real LLM

- **Local Ollama**: set `AGENT_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.2` (uses stdlib HTTP, no extra packages).
- **Gemini API**: install the optional extra (`uv pip install -e ".[gemini]"`), set `GEMINI_API_KEY`, and pass `--provider gemini` (uses `google-genai` Interactions API with `gemini-helium`).
