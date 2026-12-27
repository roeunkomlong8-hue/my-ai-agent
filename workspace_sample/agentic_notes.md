# Agentic AI Study Notes

## What Makes a System Agentic?
An AI agent combines an LLM with:
1. A tool-calling loop (observe -> decide -> act -> inspect result -> repeat).
2. Memory (short-term conversation history and persistent notes).
3. Grounded knowledge retrieval (searching workspace documents / RAG).
4. Safety guardrails (path restrictions, max step limits, and human approval).

## Human-in-the-Loop Approval
Read-only tools such as `list_files`, `read_file`, `search_notes`, and `calculate`
can run automatically. State-changing tools such as `write_file`, `delete_file`,
and `save_note` pause and request explicit human approval before running.

## Evaluation Gate
Before approving an agent for wider use, run automated evaluations covering:
- accurate tool selection
- safe error recovery
- blocked path traversal attempts
- respected approval denials
- bounded loop execution (`max_steps`)
