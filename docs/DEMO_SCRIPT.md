# Demo script

A walk through the live app in about 5 minutes, for a screen recording or a talk.
Everything shown is free: the recorded examples never touch the model quota. Only
step 5 uses live questions (two of the visitor's five).

**App:** https://paper-trail-research-assistant.streamlit.app/

Before you start: open the app once a few minutes early, because a sleeping
Streamlit Cloud app takes a moment to wake.

---

## 1. The problem (30 s)

**Show:** the app's title and the one-line description on the **Ask** tab.

**Say:** "Language models cite papers confidently, including papers that don't
exist or that they never read. Paper Trail answers questions about recent NLP
research only from 1,800 arXiv abstracts, and checks every citation in code
before you see it. If the papers don't say, it tells you."

## 2. A normal answer (60 s)

**Do:** Examples → *Answerable: multi-agent debate & hallucination*.

**Show:**
- the green *Verified answer* badge and the cited claims, each with an arXiv link;
- *Why you can trust this*: the path START → plan → retrieve → synthesize → verify → END,
  and the four passed checks;
- the *Retrieved papers* tab: each paper's keyword rank and embedding rank.

**Say:** "Two small model calls: one plans the searches, one writes the answer.
Search and checking are plain code. Blue boxes call a model, green ones don't."

## 3. Saying "I don't know" (45 s)

**Do:** *Detail only in the full paper (TurboRAG hyperparameters)*, then
*A paper that doesn't exist (arXiv 2599.01234)*.

**Say:** "The TurboRAG paper is in the corpus, but its learning rate is only in the
full text, so it declines instead of guessing. The second paper doesn't exist; it
says so and shows the closest real papers."

## 4. The stress test: what verify catches (75 s)

**Do:** *Stress test: weak prompt, verify ON (caught)*. Open the *Draft claims* tab.
Then switch to *Stress test: weak prompt, verify OFF*.

**Say:** "Here I made the prompt deliberately weak and asked the model to cite
Toolformer and ReAct, which are real but not in the corpus. The draft cites them
from memory, marked ✗. With verify on, the user never sees that draft. Same
question, same model output, verify off: the citations reach the user."

**Then:** open **Eval results** and point at the stress-test chart: on the
adversarial set the weak prompt tried 2 unbacked citations; with verify on users
saw 0, without it they saw 2.

## 5. Two engines, live (75 s, two live questions)

**Do:** *Ask your own* → *Advanced settings* → Engine: **LangGraph pipeline**. Ask:

> What methods detect hallucinations in retrieval-augmented generation?

Then the same question with Engine: **Deep Agent**.

**Show:** the live step-by-step progress; for the agent, the path agent → verify
and the *Step timeline* line with its model calls and searches.

**Say:** "The pipeline's steps are fixed. The Deep Agent decides its own searches,
but its answer goes through the same verify step. In the evals, same model,
both kept every citation valid; the agent used more model calls (2.7 vs 2 per
question) and more time, so the pipeline stays the default. The agent has its
own smaller daily limit because of that cost."

**Do:** rate one answer with the thumbs. **Say:** "The rating, plus the code
checks, go onto that run's LangSmith trace."

If the live question hits a limit or Google is busy, the app says so; carry on
with the examples, which always work.

## 6. The evidence (30 s)

**Do:** **Eval results** → scroll to *Which model writes the answers?* and
*LangGraph pipeline vs Deep Agent*.

**Say:** "Five models, three in the cloud and two local through Ollama: all 100%
citation validity, so the choice came down to speed. Every number here comes
from LangSmith experiments in the repo."

## 7. Close (15 s)

**Say:** "LangGraph for the graph, LangChain for models and middleware,
LangSmith for traces, experiments and live scoring. The code, the design notes
and the eval results are all in the repo."

---

### If something goes wrong

| Problem | What to do |
|---|---|
| App is asleep | Click the wake-up button and wait for it to load |
| "Google's model is busy" | Wait a moment, or stay on the examples |
| Live limit reached | Everything except step 5 uses examples only |
| A recorded example looks different | Examples are fixed recordings; re-record with `scripts/build_examples.py` |
