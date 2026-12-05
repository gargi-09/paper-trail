"""Reproducible data prep: stream the arXiv snapshot -> data/papers.jsonl.

Usage:
    uv run python scripts/prep_data.py                 # defaults below
    uv run python scripts/prep_data.py --per-topic 1000 # grow the corpus later

Also writes data/prep_report.json with the counts from this run, which the
README quotes (so every number there is from a real run).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from research_assistant.prep import TOPIC_PATTERNS, iter_candidates, sample_per_topic


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/arxiv-metadata-oai-snapshot.json"))
    ap.add_argument("--output", type=Path, default=Path("data/papers.jsonl"))
    ap.add_argument("--category", default="cs.CL")
    ap.add_argument("--start-year", type=int, default=2024)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--per-topic", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with args.input.open(encoding="utf-8") as f:  # streamed: never loads the whole file
        candidates = list(iter_candidates(f, args.category, args.start_year, args.end_year))
    scan_s = time.perf_counter() - t0

    chosen = sample_per_topic(candidates, args.per_topic, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for p in chosen:
            out.write(p.to_json() + "\n")

    report = {
        "params": {k: str(v) for k, v in vars(args).items()},
        "topic_patterns": TOPIC_PATTERNS,
        "candidates_total": len(candidates),
        "candidates_by_primary_topic": dict(Counter(p.primary_topic for p in candidates)),
        "corpus_total": len(chosen),
        "corpus_by_primary_topic": dict(Counter(p.primary_topic for p in chosen)),
        "corpus_multi_topic": sum(len(p.topics) > 1 for p in chosen),
        "corpus_by_year": dict(sorted(Counter(p.date[:4] for p in chosen).items())),
        "corpus_by_license": dict(Counter(p.license for p in chosen).most_common()),
        "scan_seconds": round(scan_s, 1),
    }
    report_path = args.output.with_name("prep_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("params", "topic_patterns")}, indent=2))


if __name__ == "__main__":
    main()
