"""Entry points for LangGraph Studio and ``langgraph dev`` (named in langgraph.json).

    uv run langgraph dev        # local API server + a link to Studio in the browser

Both engines are served side by side, built on one shared set of resources (corpus,
search indexes, models), so you can run the same question through each in Studio
and compare the graphs, the state after every node, and the traces.

- ``pipeline``: the LangGraph pipeline (plan -> retrieve -> synthesize -> verify)
- ``deep_agent``: the Deep Agents version (agent loop -> verify), see deep_agent.py

Input: ``{"question": "..."}``. Per-run settings (retrieval mode, top k, prompt)
come from the graph's context schema, ``RunContext``, which Studio shows as a form.
"""

from __future__ import annotations

from research_assistant.deep_agent import build_agent_graph
from research_assistant.graph import build_graph, load_resources

_res = load_resources()  # loaded once when the server imports this module

pipeline = build_graph(_res, verify=True)
deep_agent = build_agent_graph(_res, backup=_res.synth_backup)
