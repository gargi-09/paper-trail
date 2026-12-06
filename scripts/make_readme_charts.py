"""Draw the README charts as SVG, straight from evals/results/*.json.

    uv run python scripts/make_readme_charts.py

Plain SVG (no plotting library, no image service) on a white card, so the
charts read the same in GitHub's light and dark themes. Re-run after new evals.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "docs" / "charts"

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1, 2 (validated default palette)
INK, INK_2, GRID, BORDER = "#111827", "#4b5563", "#e9ebef", "#e5e7eb"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def load(ds: str, arm: str) -> dict:
    folder = RESULTS / "v2" if ds == "v2" else RESULTS
    return json.loads((folder / f"{arm}.json").read_text(encoding="utf-8"))["summary"]["overall"]


def bar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """A bar with rounded top corners, flat on the baseline."""
    if h <= 0:
        return ""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def grouped_bars(title: str, subtitle: str, groups: list[str], series: list[tuple[str, str, list[float]]],
                 y_max: float, ticks: list[float], fmt, y_label: str, note: str) -> str:
    W, H = 680, 350
    left, right, top, bottom = 64, 24, 106, 64
    pw, ph = W - left - right, H - top - bottom
    y = lambda v: top + ph - v / y_max * ph  # noqa: E731
    gw = pw / len(groups)
    bw, gap = 34, 2  # bar width, 2px surface gap between adjacent bars
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(title)}">',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10" fill="#ffffff" stroke="{BORDER}"/>',
        f'<text x="24" y="34" font-size="16" font-weight="600" fill="{INK}">{escape(title)}</text>',
        f'<text x="24" y="54" font-size="12" fill="{INK_2}">{escape(subtitle)}</text>',
    ]
    # legend (identity is never color alone: names sit next to the swatches)
    lx = 24
    for name, color, _ in series:
        out.append(f'<rect x="{lx}" y="68" width="12" height="12" rx="3" fill="{color}"/>')
        out.append(f'<text x="{lx + 18}" y="78" font-size="12" fill="{INK_2}">{escape(name)}</text>')
        lx += 30 + 7 * len(name)
    # grid + y axis labels (recessive)
    for t in ticks:
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" font-size="11" fill="{INK_2}" text-anchor="end">{fmt(t)}</text>')
    out.append(f'<text transform="translate(16,{top + ph / 2:.0f}) rotate(-90)" font-size="11" fill="{INK_2}" '
               f'text-anchor="middle">{escape(y_label)}</text>')
    # bars + value labels
    n = len(series)
    for gi, g in enumerate(groups):
        cx = left + gw * gi + gw / 2
        x0 = cx - (n * bw + (n - 1) * gap) / 2
        for si, (_, color, vals) in enumerate(series):
            v = vals[gi]
            x = x0 + si * (bw + gap)
            out.append(f'<path d="{bar_path(x, y(v), bw, y(0) - y(v))}" fill="{color}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{y(v) - 6:.1f}" font-size="12" font-weight="600" '
                       f'fill="{INK}" text-anchor="middle">{fmt(v)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{top + ph + 22}" font-size="12" fill="{INK}" text-anchor="middle">{escape(g)}</text>')
    out.append(f'<line x1="{left}" x2="{W - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="#9ca3af"/>')
    out.append(f'<text x="24" y="{H - 16}" font-size="11" fill="{INK_2}">{escape(note)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    strict, weak_v, weak_nv = load("v2", "hybrid_verify"), load("v2", "naive_verify"), load("v2", "naive_noverify")

    verify_svg = grouped_bars(
        title="What the verify step catches",
        subtitle="Citations to papers that were never retrieved, on 8 adversarial questions (dataset v2)",
        groups=["strict prompt + verify", "weak prompt + verify", "weak prompt, no verify"],
        series=[
            ("written by the model", BLUE,
             [strict["attempted_bad_citations_total"], weak_v["attempted_bad_citations_total"], weak_nv["attempted_bad_citations_total"]]),
            ("shown to the user", ORANGE,
             [strict["hallucinated_citations_total"], weak_v["hallucinated_citations_total"], weak_nv["hallucinated_citations_total"]]),
        ],
        y_max=3, ticks=[0, 1, 2, 3], fmt=lambda v: f"{v:.0f}", y_label="citations",
        note="The weak prompt cited Toolformer and ReAct from memory. With verify on, the answer went to the fallback instead.",
    )
    (OUT / "verify_catch.svg").write_text(verify_svg, encoding="utf-8")

    prompt_svg = grouped_bars(
        title="Why the strict prompt still matters",
        subtitle="Same model, retrieval and verify step; only the synthesizer prompt differs (dataset v2)",
        groups=["correct abstention", "faithfulness (judge)", "helpfulness (judge)"],
        series=[
            ("strict prompt", BLUE, [strict["correct_abstention"], strict["faithfulness"], strict["helpfulness"]]),
            ("weak prompt", ORANGE, [weak_v["correct_abstention"], weak_v["faithfulness"], weak_v["helpfulness"]]),
        ],
        y_max=1.0, ticks=[0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:.0%}", y_label="score",
        note="Abstention is scored on the 5 questions that should be declined. Verify can't fix a valid but off-topic citation.",
    )
    (OUT / "prompt_comparison.svg").write_text(prompt_svg, encoding="utf-8")
    print("wrote", *(p.relative_to(ROOT) for p in sorted(OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
