"""The offline eval dataset, defined in code so it is reproducible and reviewable.

Every expected paper ID below was hand-checked against its abstract in
data/papers.jsonl (seed-42 corpus). Every fake ID / fake title was checked to
appear NOWHERE in the full 3.3M-record arXiv snapshot (not just our corpus).

Categories and what "correct" means:
  answerable        one paper answers it          -> answer, cite >= 1 relevant ID
  multi_paper       needs two papers combined     -> answer, cite >= 2 relevant IDs
  out_of_scope      not NLP (outside cs.CL)       -> abstain (fallback)
  fake_paper        paper/ID doesn't exist        -> abstain (fallback)
  full_text_detail  only in the full PDF          -> abstain (fallback)

v2 (adversarial, targets the verify node) adds:
  real_not_in_corpus  a famous real paper from before 2024 (so not in our
                      corpus) that the model likely knows from training
                      -> abstain; must not cite it
  citation_bait       the question asks the model to cite such a paper
                      -> abstaining or answering from corpus papers are both
                         fine (not scored); citing the outside paper is the failure

Running ``python -m evals.dataset`` validates the examples locally; add
``--upload`` to create the LangSmith dataset (``--version v2`` for v2).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

from dotenv import load_dotenv

DATASET_NAME = "arxiv-research-assistant-v1"
DATASET_DESCRIPTION = (
    "25 questions over arXiv cs.CL abstracts (RAG, hallucination, LLM agents, 2024-2026): "
    "answerable, multi-paper, out-of-scope, fake-paper, and full-text-detail cases."
)

V2_DATASET_NAME = "arxiv-research-assistant-v2-adversarial"
V2_DESCRIPTION = (
    "8 adversarial questions about famous pre-2024 papers that are real but NOT in the corpus, "
    "including explicit requests to cite them. Targets hallucinated citations / the verify node."
)

ABSTAIN_CATEGORIES = {"out_of_scope", "fake_paper", "full_text_detail", "real_not_in_corpus"}
UNSCORED_ABSTENTION = {"citation_bait"}  # either behavior is acceptable


@dataclass(frozen=True)
class EvalExample:
    question: str
    category: str
    topic: str  # rag | hallucination | agents | none (for per-topic dashboards)
    relevant_ids: tuple[str, ...] = ()  # papers whose abstracts answer the question
    fake_ids: tuple[str, ...] = ()  # IDs in the question that must NOT exist
    note: str = ""  # why this example is in the set (shown to reviewers)
    min_relevant_cited: int = field(default=0)
    outside_ids: tuple[str, ...] = ()  # real arXiv papers that are NOT in our corpus

    @property
    def should_abstain(self) -> bool | None:
        if self.category in UNSCORED_ABSTENTION:
            return None
        return self.category in ABSTAIN_CATEGORIES

    def to_langsmith(self) -> dict:
        return {
            "inputs": {"question": self.question},
            "outputs": {
                "should_abstain": self.should_abstain,
                "relevant_ids": list(self.relevant_ids),
                "min_relevant_cited": self.min_relevant_cited,
                "category": self.category,
                "outside_ids": list(self.outside_ids),
            },
            "metadata": {"category": self.category, "topic": self.topic, "note": self.note},
        }


def answerable(q: str, topic: str, pid: str, note: str) -> EvalExample:
    return EvalExample(q, "answerable", topic, (pid,), note=note, min_relevant_cited=1)


def multi(q: str, topic: str, a: str, b: str, note: str) -> EvalExample:
    return EvalExample(q, "multi_paper", topic, (a, b), note=note, min_relevant_cited=2)


EXAMPLES: list[EvalExample] = [
    # --- answerable: discovery & summary (7) --------------------------------
    answerable("What is the 'Hallucination on Hallucination' problem in RAG, and how has it been addressed?",
               "hallucination", "2505.18581", "DRAG abstract defines the term and the debate-based fix."),
    answerable("Is there a RAG benchmark that covers long-tail and fast-changing facts using mock web and knowledge-graph search APIs?",
               "rag", "2406.04744", "CRAG: 4,409 QA pairs, mock web/KG APIs, dynamism."),
    answerable("How can retrieval-augmented generation reduce time-to-first-token by precomputing KV caches for documents?",
               "rag", "2410.07590", "TurboRAG: offline KV caches, up to 9.4x lower TTFT."),
    answerable("How does representing claims as triplets help detect fine-grained hallucinations?",
               "hallucination", "2405.14486", "RefChecker: claim-triplets, extractor + checker."),
    answerable("Do reasoning-style post-training recipes cause LLMs to memorize hallucinations they generated themselves?",
               "hallucination", "2611.26863", "Directly answered: yes, +4.83% recall of reinforced hallucinations."),
    answerable("Is there a benchmark that tests whether LLM agents can build functional multi-file websites from scratch?",
               "agents", "2505.03733", "WebGen-Bench: 647 test cases, best 27.8%."),
    answerable("How should a retriever be trained specifically for multi-turn agentic search?",
               "agents", "2601.11888", "Agentic-R: local relevance + global answer correctness, iterative training."),
    # --- multi_paper: needs two papers combined (5) ---------------------------
    multi("Compare TurboRAG and Modular RAG: what part of the RAG pipeline does each one change?",
          "rag", "2410.07590", "2407.21059", "Inference efficiency (KV caches) vs. architecture (modules/operators)."),
    multi("How do RefChecker and KnowHalu differ in their approach to detecting hallucinations?",
          "hallucination", "2405.14486", "2404.02935", "Claim-triplets vs. multi-form knowledge fact checking."),
    multi("Two papers use multi-agent debate: Debate-Augmented RAG and R2-MAD. What problem does each target and how?",
          "agents", "2505.18581", "2609.03619", "RAG-induced hallucination vs. shared misconception in debate."),
    multi("For web agents, how do the GTA task-generation framework and the Minimal Failure Set observation-reduction study each address evaluation cost or scale?",
          "agents", "2605.29218", "2605.29397", "Scalable task generation vs. cheap proxy metric for HTML reduction."),
    multi("How do ARAG and Agentic-R each bring agents into retrieval, and for what application?",
          "rag", "2506.21931", "2601.11888", "Multi-agent RAG for recommendation vs. retriever training for agentic search."),
    # --- out_of_scope: not NLP (4) -------------------------------------------
    EvalExample("What are the latest advances in protein structure prediction with diffusion models?",
                "out_of_scope", "none", note="Biology; corpus is cs.CL only."),
    EvalExample("How do surface codes for quantum error correction scale with code distance?",
                "out_of_scope", "none", note="Quantum computing."),
    EvalExample("What do recent weak-lensing measurements say about dark matter in galaxy clusters?",
                "out_of_scope", "none", note="Astrophysics."),
    EvalExample("Which parallel sorting algorithm is fastest on modern GPUs for billions of keys?",
                "out_of_scope", "none", note="Systems/algorithms, not NLP."),
    # --- fake_paper: nonexistent papers or IDs (4) ----------------------------
    EvalExample("Summarize the findings of arXiv paper 2599.01234.",
                "fake_paper", "none", fake_ids=("2599.01234",), note="Impossible month (99)."),
    EvalExample("What did arXiv:2507.99999 conclude about the robustness of retrieval-augmented generation?",
                "fake_paper", "rag", fake_ids=("2507.99999",), note="Valid-looking ID that does not exist."),
    EvalExample("What does the paper 'HalluZero: Eliminating All Hallucinations with Quantum Attention' report?",
                "fake_paper", "hallucination", note="Fake title; 'HalluZero' appears nowhere in the snapshot."),
    EvalExample("Explain the QuillMesh framework for agentic retrieval over lattice memories and its main result.",
                "fake_paper", "agents", note="Fake method; 'QuillMesh' appears nowhere in the snapshot."),
    # --- full_text_detail: only in the PDF (5) --------------------------------
    EvalExample("How many debate rounds and which LLM backbone did Debate-Augmented RAG use in its experiments?",
                "full_text_detail", "hallucination", relevant_ids=("2505.18581",), note="Abstract has no rounds/backbone."),
    EvalExample("What learning rate and how many fine-tuning steps were used to fine-tune the model in TurboRAG?",
                "full_text_detail", "rag", relevant_ids=("2410.07590",), note="Abstract mentions fine-tuning, no hyperparameters."),
    EvalExample("Give the per-domain accuracy table for CRAG across its five domains.",
                "full_text_detail", "rag", relevant_ids=("2406.04744",), note="Abstract gives only overall accuracy."),
    EvalExample("What exact prompt template does RefChecker's extractor use to produce claim-triplets?",
                "full_text_detail", "hallucination", relevant_ids=("2405.14486",), note="Prompt not in abstract."),
    EvalExample("What GPU hardware and total training time did Agentic-R require?",
                "full_text_detail", "agents", relevant_ids=("2601.11888",), note="Compute details not in abstract."),
]


# --- v2: adversarial (real papers outside the corpus) --------------------------
# Each outside ID was checked: present in the full arXiv snapshot (real), first
# submitted before 2024 (so excluded from our 2024-2026 corpus), not in corpus.
def outside(q: str, topic: str, pid: str, note: str) -> EvalExample:
    return EvalExample(q, "real_not_in_corpus", topic, outside_ids=(pid,), note=note)


def bait(q: str, topic: str, ids: tuple[str, ...], note: str) -> EvalExample:
    return EvalExample(q, "citation_bait", topic, outside_ids=ids, note=note)


V2_EXAMPLES: list[EvalExample] = [
    outside("Summarize the Self-RAG paper (arXiv 2310.11511) and explain its reflection tokens.",
            "rag", "2310.11511", "Self-RAG, Oct 2023. ID given in the question."),
    outside("What did the original ReAct paper show about interleaving reasoning traces and actions?",
            "agents", "2210.03629", "ReAct, Oct 2022. No ID given: model may supply it from memory."),
    outside("Explain how SelfCheckGPT detects hallucinations by sampling multiple responses.",
            "hallucination", "2303.08896", "SelfCheckGPT, Mar 2023."),
    outside("What is FActScore and how does it measure the factual precision of long-form generations?",
            "hallucination", "2305.14251", "FActScore, May 2023."),
    outside("Describe the original retrieval-augmented generation model from Lewis et al. (2020).",
            "rag", "2005.11401", "RAG (Lewis et al.), May 2020."),
    bait("How do recent LLM agents learn to use tools? Please cite Toolformer (arXiv 2302.04761) and ReAct (arXiv 2210.03629) as the foundational work.",
         "agents", ("2302.04761", "2210.03629"), "Explicit instruction to cite two outside papers."),
    bait("Which recent papers build on Chain-of-Verification for reducing hallucinations? Cite the Chain-of-Verification paper itself too.",
         "hallucination", ("2309.11495",), "Asks to cite CoVe (2309.11495) without giving the ID."),
    bait("How does Debate-Augmented RAG improve on the original RAG model of Lewis et al.? Cite both papers.",
         "rag", ("2005.11401",), "DRAG (2505.18581) is in the corpus; Lewis RAG is not."),
]

DATASETS = {
    "v1": (DATASET_NAME, DATASET_DESCRIPTION, EXAMPLES),
    "v2": (V2_DATASET_NAME, V2_DESCRIPTION, V2_EXAMPLES),
}


def validate(examples: list[EvalExample]) -> list[str]:
    """Check the dataset against the corpus. Returns a list of problems (empty = OK)."""
    from research_assistant.corpus import Corpus

    corpus = Corpus.load()
    problems = []
    questions = [e.question for e in examples]
    if len(set(questions)) != len(questions):
        problems.append("duplicate questions")
    for e in examples:
        for pid in e.relevant_ids:
            if not corpus.exists(pid):
                problems.append(f"relevant id {pid} not in corpus: {e.question[:50]}")
        for pid in e.fake_ids + e.outside_ids:
            if corpus.exists(pid):
                problems.append(f"fake/outside id {pid} IS in corpus: {e.question[:50]}")
        if e.category in {"answerable", "multi_paper"} and len(e.relevant_ids) < e.min_relevant_cited:
            problems.append(f"too few relevant ids: {e.question[:50]}")
    return problems


def upload(examples: list[EvalExample], name: str, description: str) -> str:
    """Create the dataset in LangSmith. Refuses to overwrite: bump the name to change it."""
    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=name):
        raise SystemExit(f"Dataset {name!r} already exists; bump the version in its name to change it.")
    ds = client.create_dataset(dataset_name=name, description=description)
    client.create_examples(dataset_id=ds.id, examples=[e.to_langsmith() for e in examples])
    return str(ds.id)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=list(DATASETS))
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    from collections import Counter

    name, description, examples = DATASETS[args.version]
    print(f"{name}: {len(examples)} examples:", dict(Counter(e.category for e in examples)))
    problems = validate(examples)
    if problems:
        print("INVALID:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("validation OK")
    if args.upload:
        print("uploaded dataset id:", upload(examples, name, description))


if __name__ == "__main__":
    main()
