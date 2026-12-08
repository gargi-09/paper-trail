"""Draw the compiled LangGraph as Graphviz DOT, highlighting the path a run took.

We read nodes and edges straight from ``graph.get_graph()`` (LangGraph's own
introspection), so the picture can't drift from the code. Conditional edges
are dashed and labelled. Rendering happens in the browser
(``st.graphviz_chart``), so no Graphviz binary or network call is needed.

Nodes are *filled* and colored by what they are (LLM call, plain code,
fallback), with dark text on a light tint. Filled boxes read the same on the
light and dark Streamlit themes; thin gray outlines on a transparent
background washed out on white.
"""

from __future__ import annotations

ACCENT = "#257de0"  # categorical slot 1 (validated default palette): the path a run took
EDGE = "#6b7280"  # mid gray: readable on white and on Streamlit's dark background

# kind -> (fill, border, text)
STYLES = {
    "llm": ("#dbe9fb", "#257de0", "#0b3d75"),  # blue: calls a model
    "code": ("#dcf2e3", "#2e8540", "#14532d"),  # green: plain, deterministic code
    "fallback": ("#fde7d9", "#f47230", "#7a2e0b"),  # orange: the "couldn't find it" exit
    "terminal": ("#eceef1", "#6b7280", "#1f2937"),  # START / END
    "muted": ("#f3f4f6", "#c3c8cf", "#8a929c"),  # a node this run didn't visit
}
NODE_KIND = {"plan": "llm", "synthesize": "llm", "agent": "llm", "retrieve": "code", "verify": "code", "fallback": "fallback",
             "__start__": "terminal", "__end__": "terminal"}
LEGEND = "Blue = calls an LLM · green = plain code · orange = fallback"


def graph_to_dot(graph, path: list[str] | None = None) -> str:
    g = graph.get_graph()
    visited = set(path or []) | {"__start__", "__end__"}
    seq = ["__start__", *(path or []), "__end__"]
    taken_edges = set(zip(seq, seq[1:])) if path else set()

    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; pad=0.2;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, penwidth=1.5, margin="0.2,0.08"];',
        f'  edge [color="{EDGE}", fontname="Helvetica", fontsize=10, fontcolor="{EDGE}", penwidth=1.4, arrowsize=0.8];',
    ]
    for node_id in g.nodes:
        label = {"__start__": "START", "__end__": "END"}.get(node_id, node_id)
        shape = "ellipse" if node_id in ("__start__", "__end__") else "box"
        kind = NODE_KIND.get(node_id, "code")
        if path and node_id not in visited:
            kind = "muted"
        fill, border, text = STYLES[kind]
        width = 2.5 if path and node_id in visited else 1.5
        lines.append(f'  "{node_id}" [label="{label}", shape={shape}, fillcolor="{fill}", color="{border}", '
                     f'fontcolor="{text}", penwidth={width}];')
    for e in g.edges:
        attrs = []
        if e.conditional:
            attrs.append('style="dashed"')
            if e.data:
                attrs.append(f'label=" {e.data} "')
        if (e.source, e.target) in taken_edges:
            attrs.append(f'color="{ACCENT}", fontcolor="{ACCENT}", penwidth=2.6')
        elif path:
            attrs.append('color="#b3b9c1", fontcolor="#9aa1aa"')  # not taken: present but quiet
        lines.append(f'  "{e.source}" -> "{e.target}" [{", ".join(attrs)}];')
    lines.append("}")
    return "\n".join(lines)
