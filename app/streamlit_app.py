"""Public demo app: ask the research assistant, see why to trust the answer.

    uv run streamlit run app/streamlit_app.py

Tabs:
- Ask: live questions (limited) or precomputed examples (always free), each with
  a "trace glimpse": path through the graph, verify checklist, retrieved papers,
  draft claims, per-step timing.
- Eval results: the real numbers from evals/results/*.json.
- How it works: the graph, what each node does.

Limits protect a free-tier model quota: answer cache -> daily cap (all visitors)
-> per-session cap -> model-call budget inside the rate limiter. When any limit
is hit, the examples still work.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # data/ and .cache/ paths are relative to the repo root
sys.path.insert(0, str(ROOT / "src"))  # deployed without `pip install .`; locally it's installed anyway


def _secrets_to_env() -> None:
    """Streamlit Cloud keeps secrets in st.secrets; our config reads env vars. Copy
    top-level string values over (never overriding a real env var). Locally there's
    usually no secrets.toml, and .env is used instead."""
    try:
        items = dict(st.secrets)
    except Exception:  # no secrets file
        return
    for k, v in items.items():
        if isinstance(v, (str, int, float, bool)) and k not in os.environ:
            os.environ[k] = str(v).lower() if isinstance(v, bool) else str(v)


_secrets_to_env()  # must run before research_assistant.config is imported

from research_assistant.app_support.graph_viz import LEGEND, graph_to_dot  # noqa: E402
from research_assistant.app_support import feedback  # noqa: E402
from research_assistant.app_support.guard import AnswerCache, DailyLimit  # noqa: E402
from research_assistant.app_support.recorder import run_with_steps  # noqa: E402

EXAMPLES_PATH = ROOT / "app" / "examples.json"
RESULTS_DIR = ROOT / "evals" / "results"
DAILY_LIMIT = int(os.getenv("APP_DAILY_LIMIT", "40"))
SESSION_LIMIT = int(os.getenv("APP_SESSION_LIMIT", "5"))
MAX_QUESTION_CHARS = 300
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated default palette)

st.set_page_config(page_title="arXiv Research Assistant", page_icon=":material/menu_book:", layout="wide")


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading papers, search indexes and the graph...")
def get_engine():
    """Load once per process. Returns (resources, graphs, error_message)."""
    try:
        from research_assistant.graph import build_graph, load_resources

        res = load_resources()
        return res, {True: build_graph(res, verify=True), False: build_graph(res, verify=False)}, None
    except Exception as e:  # missing data or key: the app still serves examples
        return None, None, f"{type(e).__name__}: {e}"


@st.cache_resource
def get_guards():
    return DailyLimit(DAILY_LIMIT), AnswerCache(), {"budget_day": None}


@st.cache_data
def load_examples() -> list[dict]:
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8")) if EXAMPLES_PATH.exists() else []


@st.cache_data
def load_results() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {"v1": {}, "v2": {}}
    for ds, folder in (("v1", RESULTS_DIR), ("v2", RESULTS_DIR / "v2")):
        for f in sorted(folder.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            out[ds][d["arm"]] = d
    return out


def live_available() -> tuple[bool, str]:
    if not os.getenv("GOOGLE_API_KEY"):
        return False, "Live questions are off on this deployment (no model key). The examples below still work."
    res, _, err = get_engine()
    if err:
        return False, f"Live questions are unavailable ({err}). The examples below still work."
    return True, ""


# ---------------------------------------------------------------- rendering
def status_badge(rec: dict) -> None:
    status, verify = rec["status"], rec["settings"]["verify"]
    if status == "answered" and verify:
        st.badge("Verified answer: every citation checked", icon=":material/verified:", color="green")
    elif status == "answered":
        st.badge("Unverified answer: verify step was turned off", icon=":material/warning:", color="orange")
    elif (rec.get("draft") or {}).get("claims"):  # the model wrote an answer, but verify rejected it
        st.badge("Draft blocked by verify: its citations failed the checks", icon=":material/gpp_bad:", color="red")
    else:  # the model itself said the papers don't cover it
        st.badge("Not found in the papers", icon=":material/search_off:", color="gray")


def render_checklist(rec: dict) -> None:
    st.markdown("**Verify checks** (plain code, no LLM)")
    if rec["checklist"] is None:
        st.warning("Verify was turned off for this run, so nothing was checked.", icon=":material/block:")
        return
    for c in rec["checklist"]:
        icon = ":material/check_circle:" if c["passed"] else ":material/cancel:"
        word = "Pass" if c["passed"] else "Fail"
        st.markdown(f"{icon} **{word}**: {c['label']}")
        for err in c["errors"]:
            st.caption(f"`{err}`")
    if not all(c["passed"] for c in rec["checklist"]):
        st.caption("A failed check routes to the fallback: the user sees \"I couldn't find this\" plus the closest real papers, never the unchecked draft.")


def retrieved_table(rec: dict) -> None:
    rows = []
    for i, d in enumerate(rec["retrieved"], 1):
        ranks = d.get("ranks") or {}  # e.g. {"bm25:q0": 8, "dense:q0": 1, ...}: one list per method x query
        best = lambda m: min((r for k, r in ranks.items() if k.startswith(m + ":")), default=None)  # noqa: E731
        rows.append({
            "#": i, "arXiv": d["url"], "title": d["title"], "date": d.get("date"),
            "best keyword rank": best("bm25"), "best embedding rank": best("dense"),
            "fused score": round(d["score"], 4) if d.get("score") is not None else None,
        })
    if not rows:
        st.info("Nothing was retrieved.")
        return
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={"arXiv": st.column_config.LinkColumn("arXiv", display_text=r"abs/(.*)$")},
    )
    st.caption("Hybrid search: BM25 keyword ranking and embedding ranking, fused with reciprocal rank fusion. "
               "Each search query gets its own keyword and embedding list; best rank = its highest position in any of them. "
               "None = that method didn't put the paper in its top 20.")


def draft_view(rec: dict) -> None:
    draft = rec.get("draft") or {}
    retrieved = {d["id"] for d in rec["retrieved"]}
    claims = draft.get("claims") or []
    if not claims:
        st.markdown(f"The model made no claims. Its reason: _{draft.get('not_found_reason') or 'none given'}_")
        return
    st.caption("What the model wrote before verification. Citations marked ✗ were not among the retrieved papers.")
    for i, cl in enumerate(claims, 1):
        cites = " ".join(
            f"`{c}` ✓" if c in retrieved else f"`{c}` ✗ not retrieved" for c in cl.get("citations", [])
        ) or "_no citation_"
        st.markdown(f"{i}. {cl['text']}  \n&nbsp;&nbsp;&nbsp;&nbsp;{cites}")


def step_summary(node: str, update: dict) -> str:
    if node == "plan":
        return f"{len(update.get('queries', []))} search queries"
    if node == "retrieve":
        return f"{len(update.get('retrieved', []))} papers"
    if node == "synthesize":
        n = len((update.get("draft") or {}).get("claims") or [])
        return f"{n} claims, cites {', '.join(update.get('citations', [])) or 'nothing'}"
    if node == "verify":
        v = update.get("verification") or {}
        return "all checks passed" if v.get("passed") else f"{len(v.get('errors', []))} problem(s) found"
    if node == "fallback":
        return "replaced the answer with \"couldn't find\" + closest papers"
    return ""


def timeline(rec: dict, replayed: bool) -> None:
    df = pd.DataFrame([{"step": s["node"], "ms": s["ms"], "what happened": step_summary(s["node"], s["update"])}
                       for s in rec["steps"]])
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "ms": st.column_config.ProgressColumn("time (ms)", min_value=0, max_value=max(1, int(df["ms"].max())), format="%d"),
    })
    note = (" Example runs replay recorded model responses, so these timings are near zero; live runs show real latency."
            if replayed else "")
    st.caption(f"From `graph.stream(stream_mode=\"updates\")`: one update per finished node. Total {rec['total_ms']} ms.{note}")


def render_record(rec: dict, graphs, replayed: bool = False) -> None:
    status_badge(rec)
    st.markdown(rec["final_answer"])
    s = rec["settings"]
    st.caption(f"Retrieval: {s['retrieval_mode']} · verify: {'on' if s['verify'] else 'off'} · prompt: {s['prompt']}"
               + (f" · recorded {rec['created_at'][:10]}" if replayed else ""))

    st.subheader("Why you can trust this", divider="gray")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Path through the LangGraph graph**")
        if graphs:
            st.graphviz_chart(graph_to_dot(graphs[s["verify"]], rec["path"]), width="stretch")
        st.caption(" → ".join(["START", *rec["path"], "END"]))
    with right:
        render_checklist(rec)

    t1, t2, t3, t4, t5 = st.tabs(["Retrieved papers", "Draft claims", "Search queries", "Step timeline", "Raw record"])
    with t1:
        retrieved_table(rec)
    with t2:
        draft_view(rec)
    with t3:
        st.caption("The planner rewrites the question into search queries; the original question is always kept first.")
        for q in rec["queries"]:
            st.markdown(f"- {q}")
    with t4:
        timeline(rec, replayed)
    with t5:
        st.json(rec, expanded=False)


# ---------------------------------------------------------------- live runs
def run_live(question: str, mode: str, verify: bool, prompt: str) -> tuple[dict | None, str | None, bool]:
    """Returns (record, error, from_cache)."""
    from research_assistant.budget import BudgetExceeded
    from research_assistant.cli import run_config

    daily, cache, state = get_guards()
    key = AnswerCache.key(question, mode, verify, prompt)
    if (hit := cache.get(key)) is not None:
        return hit, None, True
    if st.session_state.live_used >= SESSION_LIMIT:
        return None, f"You've used your {SESSION_LIMIT} live questions for this session. The examples are still free to explore.", False
    if not daily.try_reserve():
        return None, "Today's shared limit of live questions is used up (it resets at midnight UTC). The examples are still free to explore.", False

    res, graphs, _ = get_engine()
    today = datetime.now(timezone.utc).date()
    if state["budget_day"] != today:  # the model-call budget is per day too
        res.budget.reset()
        state["budget_day"] = today
    st.session_state.live_used += 1

    cfg = run_config(res, question, mode, verify, source="app")
    cfg["metadata"]["prompt"] = prompt
    # Choose the trace's ID up front, so scores and ratings can be attached to it later.
    run_id, started = uuid.uuid4(), datetime.now(timezone.utc)
    cfg["run_id"] = run_id
    try:
        with st.status("Running the graph...", expanded=True) as box:
            def on_step(node, update, ms):
                box.write(f"**{node}** ({ms} ms): {step_summary(node, update)}")
            rec = run_with_steps(graphs[verify], question, _context(mode, prompt), verify=verify, config=cfg, on_step=on_step)
            box.update(label=f"Done in {rec['total_ms'] / 1000:.1f} s", state="complete", expanded=False)
    except Exception as e:
        # Failed before answering: don't charge the visitor or today's shared allowance.
        st.session_state.live_used -= 1
        daily.release()
        if isinstance(e, BudgetExceeded):
            return None, "The model-call budget for today is used up. The examples are still free to explore.", False
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            return None, "The free model tier is rate-limited right now. Try again in a minute, or explore the examples.", False
        if "503" in msg or "UNAVAILABLE" in msg:
            return None, "Google's model is busy right now (high demand, usually brief). Try again in a moment, or explore the examples.", False
        return None, f"Something went wrong ({type(e).__name__}). The examples still work.", False
    rec["run_id"], rec["trace_started"] = str(run_id), started.isoformat()
    if feedback.tracing_on():
        try:  # scoring must never break an answer
            feedback.send(rec["run_id"], started, feedback.live_scores(rec, res.corpus.exists))
        except Exception:
            pass
    cache.put(key, rec)
    return rec, None, False


def _send_rating(rec: dict, key: str) -> None:
    value = st.session_state.get(key)
    if value is None:
        return
    try:
        feedback.rate(rec["run_id"], datetime.fromisoformat(rec["trace_started"]), thumbs_up=bool(value))
        st.toast("Thanks: your rating is attached to this answer's trace.", icon=":material/check:")
    except Exception:
        st.toast("Couldn't save the rating right now.", icon=":material/error:")


def rating_widget(rec: dict) -> None:
    """Thumbs up/down for a live answer, sent to LangSmith as feedback on its trace."""
    if not rec.get("run_id") or not feedback.tracing_on():
        return
    key = f"rating_{rec['run_id']}"
    left, right = st.columns([1, 6], vertical_alignment="center")
    with left:
        st.feedback("thumbs", key=key, on_change=_send_rating, args=(rec, key))
    with right:
        st.caption("Was this answer useful?")


def _context(mode: str, prompt: str):
    from research_assistant.graph import RunContext

    return RunContext(retrieval_mode=mode, prompt=prompt)


# ---------------------------------------------------------------- tabs
def ask_tab() -> None:
    examples = load_examples()
    ok, why_not = live_available()
    graphs = get_engine()[1]

    st.markdown("Ask about **RAG, hallucination or LLM agents**. Answers come only from 1,800 arXiv cs.CL abstracts "
                "(2024–2026); every claim cites a paper, and if the papers don't say, it tells you so.")

    source = st.segmented_control("Source", ["Examples (free)", "Ask your own"], default="Examples (free)",
                                  label_visibility="collapsed")
    if source == "Ask your own":
        if not ok:
            st.info(why_not, icon=":material/info:")
            return
        daily, _, _ = get_guards()
        counter = st.empty()  # filled at the end, so it reflects this run
        try:
            ask_own(graphs)
        finally:
            counter.caption(f"Live questions left: {max(0, SESSION_LIMIT - st.session_state.live_used)} this session · "
                            f"{daily.remaining()} today for everyone. Repeated questions are served from cache for free.")
        st.caption("Questions you ask are traced in the author's LangSmith project to evaluate and improve the app. "
                   "Don't enter personal information.")
        return

    if not examples:
        st.info("No examples found. Run `python scripts/build_examples.py`.")
        return
    labels = {e["label"]: e for e in examples}
    choice = st.selectbox("Pick an example", list(labels))
    ex = labels[choice]
    st.info(f"**{ex['question']}**  \n{ex['blurb']}", icon=":material/lightbulb:")
    render_record(ex, graphs, replayed=True)


def ask_own(graphs) -> None:
    with st.form("ask"):
        q = st.text_input("Your question", max_chars=MAX_QUESTION_CHARS,
                          placeholder="e.g. What methods detect hallucinations in retrieval-augmented generation?")
        with st.expander("Advanced settings"):
            mode = st.radio("Retrieval", ["hybrid", "keyword", "dense"], horizontal=True,
                            help="hybrid = keyword + embeddings fused; the default and best in our evals")
            verify = st.toggle("Verify citations", value=True, help="Turn off to see what an unchecked answer looks like")
            prompt = st.radio("Prompt", ["strict", "naive"], horizontal=True,
                              help="naive = deliberately weak prompt that invites citing from memory (stress test)")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        q = (q or "").strip()
        if len(q) < 8:
            st.warning("Please write a full question.")
            return
        st.session_state.pop("last_live", None)
        rec, err, cached = run_live(q, mode, verify, prompt)
        if err:
            st.warning(err, icon=":material/hourglass_disabled:")
            return
        st.session_state.last_live = {"rec": rec, "cached": cached}
    # Kept in session state so the answer stays on screen when the page reruns (e.g. after a rating).
    if last := st.session_state.get("last_live"):
        if last["cached"]:
            st.caption("Served from cache: this exact question and settings were asked before.")
        rating_widget(last["rec"])
        render_record(last["rec"], graphs)


def pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def arm_table(arms: dict[str, dict], metrics: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for arm, d in arms.items():
        o = d["summary"]["overall"]
        row = {"arm": arm, "retrieval": d["mode"], "verify": "on" if d["verify"] else "off",
               "prompt": d.get("prompt") or "strict", "n": o["n"]}
        for key, label in metrics:
            v = o.get(key)
            row[label] = v if key.endswith("_total") else pct(v)
        rows.append(row)
    return pd.DataFrame(rows)


def results_tab() -> None:
    res = load_results()
    v1, v2 = res["v1"], res["v2"]
    if not v1:
        st.info("No eval results found in evals/results/.")
        return
    hv, nv, nn = v1.get("hybrid_verify"), v2.get("naive_verify"), v2.get("naive_noverify")

    st.markdown("Real runs of LangSmith experiments, scored by code evaluators plus an LLM judge. "
                f"Models: planner `{hv['models']['planner']}`, synthesizer `{hv['models']['synth']}`, judge `{hv['models']['judge']}`.")
    c1, c2, c3, c4 = st.columns(4)
    o = hv["summary"]["overall"]
    c1.metric("Correct abstention (v1)", pct(o["correct_abstention"]), help=f"{o['n']} questions, hybrid + verify")
    c2.metric("Citation validity (v1)", pct(o["citation_validity"]), help="Share of answers whose every citation exists and was retrieved")
    if nv and nn:
        on, off = nv["summary"]["overall"], nn["summary"]["overall"]
        c3.metric("Unbacked citations blocked", f"{on['caught_by_verify_total']} of {on['attempted_bad_citations_total']}",
                  help="Stress test: a deliberately weak prompt on 8 tricky questions. The model cited papers it never "
                       "retrieved (Toolformer, ReAct) from memory. Verify blocked every one: users saw "
                       f"{on['hallucinated_citations_total']}.")
        c4.metric("Seen by users without verify", off["hallucinated_citations_total"],
                  help="The same model output with the verify step removed: these unbacked citations reach the user.")

    if nv and nn:
        st.subheader("Stress test: what the verify step catches", divider="gray")
        data = pd.DataFrame([
            {"arm": "verify ON", "series": "attempted by the model", "citations": nv["summary"]["overall"]["attempted_bad_citations_total"]},
            {"arm": "verify ON", "series": "shown to the user", "citations": nv["summary"]["overall"]["hallucinated_citations_total"]},
            {"arm": "verify OFF", "series": "attempted by the model", "citations": nn["summary"]["overall"]["attempted_bad_citations_total"]},
            {"arm": "verify OFF", "series": "shown to the user", "citations": nn["summary"]["overall"]["hallucinated_citations_total"]},
        ])
        chart = (
            alt.Chart(data)
            .mark_bar(size=26, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("arm:N", title=None, sort=["verify ON", "verify OFF"], axis=alt.Axis(labelAngle=0, domain=False, ticks=False)),
                xOffset=alt.XOffset("series:N", sort=["attempted by the model", "shown to the user"]),
                y=alt.Y("citations:Q", title="unretrieved citations", axis=alt.Axis(tickMinStep=1, grid=True, gridOpacity=0.3, domain=False)),
                color=alt.Color("series:N", sort=["attempted by the model", "shown to the user"],
                                scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["arm", "series", "citations"],
            )
            .properties(height=260)
            .configure_view(strokeWidth=0)
        )
        left, right = st.columns([2, 3])
        left.altair_chart(chart, width="stretch")
        with right:
            st.markdown(
                "A deliberately weak (\"naive\") prompt was run on 8 adversarial questions that bait it into citing famous "
                "papers outside the dataset (Toolformer, ReAct). Same model, same prompt, same answers, with and without verify:")
            bait = [r for r in nv["rows"] if r["scores"].get("attempted_bad_citations")]
            nn_rows = {r["question"]: r for r in nn["rows"]}
            for r in bait:
                shown_off = nn_rows.get(r["question"], {}).get("citations", [])
                st.markdown(f"- _{r['question']}_  \n  model cited {', '.join(f'`{c}`' for c in r['draft_citations'])}  \n"
                            f"  verify ON showed: **{', '.join(r['citations']) or 'nothing (fallback)'}** · "
                            f"verify OFF showed: **{', '.join(shown_off) or 'nothing'}**")
            st.caption("Verify catches citations to papers that weren't retrieved. It can't catch a real, retrieved paper cited "
                       "for something it doesn't say; that's what the LLM-judge faithfulness score is for.")

    metrics = [("citation_validity", "citation validity"), ("correct_abstention", "correct abstention"),
               ("cites_expected_papers", "cites expected papers"), ("faithfulness", "faithfulness (judge)"),
               ("helpfulness", "helpfulness (judge)"), ("hallucinated_citations_total", "bad citations shown")]
    st.subheader("v1: 25 questions (answerable, multi-paper, full-text-only, fake papers, out of scope)", divider="gray")
    st.dataframe(arm_table(v1, metrics), hide_index=True, width="stretch")
    st.caption("keyword_verify's one miss: it answered a protein question using a paper that is arguably relevant, a labelling edge case.")
    if v2:
        st.subheader("v2: 8 adversarial questions (real papers outside the dataset, citation bait)", divider="gray")
        st.dataframe(arm_table(v2, metrics + [("attempted_bad_citations_total", "bad citations attempted"),
                                              ("caught_by_verify_total", "caught by verify")]),
                     hide_index=True, width="stretch")
        st.caption("Strict prompt: 4/5 correct abstentions. The one \"miss\" (SelfCheckGPT) is a labelling issue: two papers in "
                   "the dataset genuinely discuss it. The naive prompt drops abstention to 1/5, which verify can't fix, since its "
                   "citations were valid but loosely related.")


def how_tab() -> None:
    graphs = get_engine()[1]
    st.markdown("A **LangGraph** `StateGraph` with five nodes. Each node reads the shared state and returns an update.")
    if graphs:
        st.graphviz_chart(graph_to_dot(graphs[True]), width="stretch")
        st.caption(f"{LEGEND}. Drawn from `graph.get_graph()`, so it can't drift from the code. Dashed = conditional edge.")
    st.markdown("""
| Node | What it does | Uses an LLM? |
|---|---|---|
| **plan** | Rewrites the question into up to 3 search queries (structured output) | yes, small model |
| **retrieve** | Hybrid search: BM25 keywords + `bge-small` embeddings, fused with reciprocal rank fusion. An arXiv ID in the question is looked up directly. | no |
| **synthesize** | Writes claims, each with arXiv citations, only from the retrieved abstracts (structured output) | yes |
| **verify** | Plain code: every claim cited, every cited ID exists and was retrieved | **no**, deterministic |
| **fallback** | "I couldn't find this in the papers" + the closest real papers | no |

**Why a deterministic verify step?** An LLM grading its own citations can be fooled the same way it was. A set-membership
check can't: a citation is either among the retrieved papers or it isn't. It runs in microseconds and costs nothing.

**LangSmith** traces every run (graph → node → LLM call, with tokens and latency); the eval results tab comes from
LangSmith experiments over a dataset built in code. **Limits** protect the free model tier: an answer cache, a daily cap
for everyone, a per-session cap, and a hard model-call budget inside the rate limiter.
""")


# ---------------------------------------------------------------- page
if "live_used" not in st.session_state:
    st.session_state.live_used = 0

st.title("arXiv Research Assistant")
st.caption("LangGraph · LangChain · LangSmith · answers only from the papers, with checked citations")
ask, results, how = st.tabs(["Ask", "Eval results", "How it works"])
with ask:
    ask_tab()
with results:
    results_tab()
with how:
    how_tab()
