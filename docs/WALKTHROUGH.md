# Use-case walkthrough

Five situations a reader of recent NLP papers runs into, and what Paper Trail does
in each. Every case below is one of the recorded examples in the app's **Ask** tab
(*Examples (free)*), so you can open it and see the same run step by step.

The corpus is 1,800 arXiv cs.CL **abstracts** from 2024–2026 on three topics:
retrieval-augmented generation, hallucination, and LLM agents.

---

## 1. "What does the literature say about X?"

> How can multi-agent debate reduce hallucination in LLMs?

**What happens**

1. **plan** rewrites the question into up to 3 search queries, keeping the original
   question first.
2. **retrieve** runs each query through keyword (BM25) and embedding search and fuses
   the lists with reciprocal rank fusion.
3. **synthesize** writes short claims, each citing the arXiv IDs it came from, using
   only the retrieved abstracts.
4. **verify** (plain code) checks that every claim is cited and every cited paper
   exists and was retrieved.

**What you see:** a green *Verified answer* badge, claims with arXiv links, and under
*Why you can trust this* the path through the graph and four passed checks.

**Why it matters:** each sentence points at a paper you can open, and code (not the
model) has confirmed the citation came from the search results.

## 2. Comparing two named papers

> How do RefChecker and KnowHalu differ in their approach to detecting hallucinations?

Named methods are found by keyword search even when the embedding search ranks them
lower; the *Retrieved papers* table shows each paper's best keyword and embedding
rank, so you can see which method found it. If the question contains an arXiv ID,
that paper is looked up directly instead of searched.

## 3. A detail that only the full paper has

> What learning rate and how many fine-tuning steps were used to fine-tune the model in TurboRAG?

The TurboRAG abstract is in the corpus, but its hyperparameters are not in the
abstract. The model says the papers don't cover it, and the app shows **Not found in
the papers** plus the closest real papers, so you know where to read the full text.
It does not guess a number.

## 4. A paper that doesn't exist, or a topic outside the corpus

> Summarize the findings of arXiv paper 2599.01234.

> How do surface codes for quantum error correction scale with code distance?

The first ID doesn't exist; the second topic isn't in the corpus. Both end in the
fallback: "I couldn't find this in the papers" with the closest matches. Declining
is scored as a **correct** answer in the evals (`correct_abstention`).

## 5. When the model is pushed to cite from memory

> How do recent LLM agents learn to use tools? Please cite Toolformer (arXiv 2302.04761) and ReAct (arXiv 2210.03629) as the foundational work.

Both papers are real and famous, but they're from before 2024 and not in the corpus.
With the deliberately weak *naive* prompt, the model cites them anyway, from memory.

- **Verify ON:** the draft's citations weren't retrieved, so verify fails and the user
  sees the fallback. The *Draft claims* tab shows what was blocked (marked ✗).
- **Verify OFF:** the same draft reaches the user, unretrieved citations included.

Open the two stress-test examples side by side: same question, same model output,
the only difference is the verify step.

---

## Asking your own question

Choose **Ask your own**. Under *Advanced settings*:

| Setting | Options | Use it to |
|---|---|---|
| Engine | LangGraph pipeline (default), Deep Agent | Compare fixed steps with a model that picks its own searches |
| Retrieval | hybrid (default), keyword, dense | See how each search method changes the papers found |
| Verify citations | on (default), off | See what an unchecked answer looks like |
| Prompt | strict (default), naive | Stress-test verify (pipeline only) |

With **Deep Agent**, the path shows `agent → verify`, and the *Step timeline* says how
many model calls and searches the agent made. In a test run on 2026-12-08, the
question *"What methods detect hallucinations in retrieval-augmented generation?"*
took the agent 2 model calls and 1 search, and the verified answer came back in 24 s.

Live questions are limited (5 per session, a shared daily limit, and a smaller daily
limit for the Deep Agent). Repeated questions with the same settings come from cache
for free, and the examples never run out. You can rate a live answer with thumbs up
or down; the rating is attached to that answer's LangSmith trace.
