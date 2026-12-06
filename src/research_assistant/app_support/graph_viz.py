"""Draw the compiled LangGraph as Graphviz DOT, highlighting the path a run took.

We read nodes and edges straight from ``graph.get_graph()`` (LangGraph's own
introspection), so the picture can't drift from the code. Conditional edges
are dashed and labelled. Rendering happens in the browser
(``st.graphviz_chart``), so no Graphviz binary or network call is needed.
"""

from __future__ import annotations

ACCENT = "#257de0"  # categorical slot 1 (validated default palette)
MUTED = "#9c9c9c"


def graph_to_dot(graph, path: list[str] | None = None) -> str:
    g = graph.get_graph()
    taken = set(path or [])
    seq = ["__start__", *(path or []), "__end__"]
    taken_edges = set(zip(seq, seq[1:])) if path else set()

    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent";',
        '  node [shape=box, style="rounded", fontname="Helvetica", fontsize=11, color="#9c9c9c", fontcolor="#9c9c9c"];',
        '  edge [color="#9c9c9c", fontname="Helvetica", fontsize=9, fontcolor="#9c9c9c"];',
    ]
    for node_id in g.nodes:
        label = {"__start__": "START", "__end__": "END"}.get(node_id, node_id)
        shape = "ellipse" if node_id in ("__start__", "__end__") else "box"
        on = node_id in taken or (path and node_id in ("__start__", "__end__"))
        style = f'color="{ACCENT}", fontcolor="{ACCENT}", penwidth=2' if on else ""
        lines.append(f'  "{node_id}" [label="{label}", shape={shape} {"," + style if style else ""}];')
    for e in g.edges:
        attrs = []
        if e.conditional:
            attrs.append('style="dashed"')
            if e.data:
                attrs.append(f'label="{e.data}"')
        if (e.source, e.target) in taken_edges:
            attrs.append(f'color="{ACCENT}", penwidth=2')
        lines.append(f'  "{e.source}" -> "{e.target}" [{", ".join(attrs)}];')
    lines.append("}")
    return "\n".join(lines)
