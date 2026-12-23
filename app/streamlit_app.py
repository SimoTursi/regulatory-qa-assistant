"""Regulatory Q&A assistant for life sciences: Streamlit app (step 6).

    make app        # = streamlit run app/streamlit_app.py, opens http://localhost:8501

Laid out like a website: a navigation bar, a hero with a real cited answer, "How it works", the
question tool in its own section, the cited answer next to the passages to verify, feedback, and
a footer with the disclaimer and the GitHub link. All logic is in src/regqa/app_logic.py; this
file only draws it. Custom CSS is limited to the page chrome (nav, hero, footer, section band).
"""

from __future__ import annotations

import html

import streamlit as st
from dotenv import load_dotenv

from regqa import app_logic, audit, generate
from regqa.retrieve import load_chunks
from regqa.routing import RouteDecision

load_dotenv(audit.PROJECT_ROOT / ".env")
st.set_page_config(page_title="Regulatory Q&A assistant", page_icon="⚕️", layout="wide")

INK = "#14213d"
# Topic chips: tinted background + dark text of the same hue; the topic name is always written,
# so colour is never the only cue.
CHIP = {
    "gcp": ("#e3eefc", "#1b5fb0"),
    "csv_di": ("#eee8fb", "#5b3db0"),
    "pv": ("#fdebe1", "#a8481a"),
    "gmp": ("#e2f4ea", "#1d7a4d"),
    "submissions": ("#fbf1d8", "#7d5c00"),
    "out_of_scope": ("#eeeeee", "#555555"),
}
AREA_EMOJI = {"gcp": "🧪", "csv_di": "🖥️", "pv": "💊", "gmp": "🏭", "submissions": "📄"}
STATUS = {  # badge text, colour and icon per answer status
    "answered": ("Answered with citations", "green", ":material/check_circle:"),
    "not_covered": ("Not covered by the documents", "orange", ":material/block:"),
    "invalid": ("Blocked: citations failed the check", "red", ":material/error:"),
    "error": ("No answer (error)", "red", ":material/error:"),
}
# A real statement from the evaluation run (csv-12, prompt v1.1), shown in the hero as an
# example of what a cited answer looks like.
HERO_EXAMPLE = {
    "question": "Can generative AI or LLMs be used in critical GMP applications?",
    "statement": "Draft Annex 22 does not apply to Generative AI and Large Language Models "
    "(LLMs), and such models should not be used in critical GMP applications.",
    "source": "EU GMP Annex 22 (draft), section 10, p. 2",
}

st.html(
    f"""
<style>
.nav {{display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
  gap: .5rem 1.5rem; padding: .4rem 0 1rem 0; border-bottom: 1px solid #d6e0ec;}}
.nav .brand {{font-family: "Source Serif Pro", "Source Serif 4", Georgia, serif;
  font-size: 1.25rem; font-weight: 600; color: {INK}; text-decoration: none;}}
.nav .links a {{color: {INK}; text-decoration: none; margin-left: 1.6rem; font-size: .98rem;}}
.nav .links a:hover, .nav .links a:focus-visible {{color: #1d63b8; text-decoration: underline;}}

.hero {{display: grid; grid-template-columns: 1.15fr 1fr; gap: 3rem; align-items: center;
  padding: 3.2rem 0 3rem 0;}}
.hero h1 {{font-family: "Source Serif Pro", "Source Serif 4", Georgia, serif; font-weight: 600;
  font-size: 2.7rem; line-height: 1.15; color: {INK}; margin: 0 0 1rem 0; padding: 0;
  max-width: 18ch;}}
.hero p.lede {{font-size: 1.12rem; line-height: 1.6; color: #3a4a66; margin: 0 0 1.6rem 0;
  max-width: 60ch;}}
.hero a.cta {{display: inline-block; background: #1d63b8; color: #fff; text-decoration: none;
  padding: .7rem 1.3rem; border-radius: .5rem; font-weight: 600;}}
.hero a.cta:hover, .hero a.cta:focus-visible {{background: #174f93;}}
.hero a.secondary {{margin-left: 1.2rem; color: #1d63b8; text-decoration: none;
  font-weight: 600;}}

.excerpt {{background: #ffffff; border: 1px solid #d6e0ec; border-left: 4px solid #1d63b8;
  border-radius: .5rem; padding: 1.4rem 1.6rem; margin: 0;
  box-shadow: 0 10px 30px -18px rgba(20, 33, 61, .45);}}
.excerpt .label {{font-size: .85rem; color: #5b6b85; margin: 0 0 .8rem 0;}}
.excerpt .q {{font-weight: 600; color: {INK}; margin: 0 0 .7rem 0;}}
.excerpt .a {{font-family: "Source Serif Pro", "Source Serif 4", Georgia, serif;
  font-size: 1.12rem; line-height: 1.65; color: {INK}; margin: 0 0 .9rem 0;}}
.excerpt mark {{background: #fff1b8; color: inherit; padding: .05em .15em;}}
.excerpt .src {{font-size: .9rem; color: #1d63b8; margin: 0;}}

.chip {{display: inline-block; padding: .25rem .75rem; border-radius: 999px; font-weight: 600;
  font-size: .9rem; margin: 0 .4rem .4rem 0;}}
.question {{font-family: "Source Serif Pro", "Source Serif 4", Georgia, serif;
  font-size: 1.35rem; font-weight: 600; color: {INK}; margin: .4rem 0 .6rem 0;}}

.st-key-ask_section {{background: #f1f5fa; border-radius: .9rem; padding: 2rem 2.2rem;}}

.footer {{margin-top: 3.5rem; padding: 2rem 0 1rem 0; border-top: 1px solid #d6e0ec;
  color: #4a5a75; font-size: .92rem; line-height: 1.6;}}
.footer .cols {{display: grid; grid-template-columns: 2fr 1fr; gap: 2rem;}}
.footer a {{color: #1d63b8;}}

@media (max-width: 900px) {{
  .hero {{grid-template-columns: 1fr; gap: 2rem; padding-top: 2rem;}}
  .hero h1 {{font-size: 2.1rem;}}
  .footer .cols {{grid-template-columns: 1fr;}}
  .nav .links a {{margin-left: 0; margin-right: 1.2rem;}}
}}
</style>
"""
)


@st.cache_resource(show_spinner="Loading the search index and the embedding model (once)...")
def assistant():
    return app_logic.load_assistant()


@st.cache_resource
def backend():
    return generate.get_backend()


@st.cache_data
def chunks():
    return load_chunks()


def set_question(text: str) -> None:
    st.session_state.question = text


def chip(key: str, text: str) -> str:
    bg, fg = CHIP.get(key, CHIP["out_of_scope"])
    return f'<span class="chip" style="background:{bg};color:{fg}">{html.escape(text)}</span>'


def topic_chip(decision: RouteDecision) -> str:
    view = app_logic.topic_view(decision)
    return chip(decision.label if view.confident else "out_of_scope", f"Topic: {view.text}")


def show_result(record: generate.AnswerRecord, decision: RouteDecision, footer: str) -> None:
    """The question, its status and topic, then the answer next to the passages to verify."""
    text, color, icon = STATUS.get(record.status, STATUS["error"])
    st.html(f'<div class="question">{html.escape(record.question)}</div>')
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge(text, icon=icon, color=color)
        st.html(topic_chip(decision), width="content")
    topic = app_logic.topic_view(decision)
    if topic.warning:
        st.warning(topic.warning, icon=":material/explore_off:")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Answer")
        if record.status == "answered":
            st.markdown("\n".join(app_logic.statement_lines(record)))
            if record.gaps:
                st.markdown("**Not covered by the retrieved passages**")
                st.markdown("\n".join(f"- {g}" for g in record.gaps))
        elif record.status == "not_covered":
            st.markdown(f"**{generate.NOT_COVERED}**")
            if record.gaps:
                st.markdown("\n".join(f"- {g}" for g in record.gaps))
        else:
            st.error(record.render())
        st.caption(footer)
    with right:
        st.markdown("#### Sources to verify")
        for card in app_logic.passage_cards(record):
            section = f", section {card['section']}" if card["section"] else ""
            mark = " (cited)" if card["cited"] else ""
            with st.expander(f"{card['pid']}: {card['document']}{section}, {card['pages']}{mark}",
                             expanded=card["cited"],
                             icon=":material/check_circle:" if card["cited"] else None):  # fmt: skip
                st.caption(f"{card['title']} ({card['version']})")
                st.write(card["text"])
                if card["link"]:
                    st.link_button(card["link_label"], card["link"])


# --- Navigation bar --------------------------------------------------------------------------------
st.html(
    f"""
<nav class="nav" aria-label="Main">
  <span class="brand">⚕️ Regulatory Q&amp;A assistant</span>
  <div class="links">
    <a href="#how-it-works">How it works</a>
    <a href="#ask-a-question">Ask a question</a>
    <a href="{app_logic.REPO_URL}" target="_blank" rel="noopener">GitHub</a>
  </div>
</nav>
"""
)

# --- Hero: what it does, shown with a real cited answer --------------------------------------------
n_docs = chunks()["doc_id"].nunique()
ex = HERO_EXAMPLE
st.html(
    f"""
<section class="hero">
  <div>
    <h1>Find the guideline passage behind every answer</h1>
    <p class="lede">For regulatory affairs and clinical operations teams in pharma and biotech.
    Ask a question in your own words: the assistant answers from {n_docs} public EMA, European
    Commission, FDA and ICH guidelines, cites the exact passage for each statement, and tells you
    when the documents do not cover it. You verify and decide.</p>
    <a class="cta" href="#ask-a-question">Ask a question</a>
    <a class="secondary" href="#how-it-works">How it works</a>
  </div>
  <figure class="excerpt">
    <p class="label">Example answer from the evaluation run</p>
    <p class="q">{html.escape(ex["question"])}</p>
    <p class="a"><mark>{html.escape(ex["statement"])}</mark></p>
    <p class="src">{html.escape(ex["source"])}</p>
  </figure>
</section>
"""
)

# --- How it works ----------------------------------------------------------------------------------
st.markdown("## How it works")
steps = [
    ("1. Ask in your own words",
     "Type a question the way you would ask a colleague, or start from an example below."),
    ("2. Read a cited answer",
     "Each statement points to the guideline, section and page it comes from. If the documents "
     "do not cover the question, the assistant says so instead of guessing."),
    ("3. Verify and decide",
     "Open the passage next to the answer, or the PDF at the cited page. The decision stays "
     "with you."),
]  # fmt: skip
for col, (head, body) in zip(st.columns(3, gap="large"), steps, strict=True):
    col.markdown(f"**{head}**")
    col.write(body)
areas = "".join(
    chip(key, f"{AREA_EMOJI.get(key, '')} {name}")
    for key, name in app_logic.TOPIC_NAMES.items()
    if key != "out_of_scope"
)
st.html(f'<p style="margin:.6rem 0 .4rem 0;color:#4a5a75">Areas covered</p>{areas}')
st.space("medium")

# --- The tool --------------------------------------------------------------------------------------
with st.container(key="ask_section"):
    st.markdown("## Ask a question")
    st.caption("Start from an example, or write your own question.")
    # One wrapping row: each button is as wide as its full question, never cut.
    with st.container(horizontal=True, wrap=True, gap="small"):
        for i, example in enumerate(app_logic.EXAMPLES):
            st.button(example, key=f"example_{i}", on_click=set_question, args=(example,),
                      width="content")  # fmt: skip
    question = st.text_area(
        "Your question",
        key="question",
        height=90,
        placeholder="e.g. Can we sign GMP records electronically instead of by hand in the EU?",
    )
    c_k, c_filter, c_ask = st.columns([2, 2, 1], vertical_alignment="bottom", gap="large")
    k = c_k.slider("Passages given to the model", 3, 10, 5)
    use_filter = c_filter.toggle(
        "Limit search to the predicted topic (experimental)",
        value=False,
        help="Off by default: on the evaluation questions it did not change which passages were "
        "found (reports/router/routing_retrieval.md).",
    )
    ask = c_ask.button("Ask", type="primary", disabled=not question.strip(),
                       icon=":material/search:", width="stretch")  # fmt: skip
    st.caption(generate.DISCLAIMER)

if ask:
    with st.spinner("Searching the guidelines and writing a cited answer..."):
        record, decision, entry = app_logic.run_question(
            question.strip(), assistant(), backend(), k=k, use_filter=use_filter
        )
    st.session_state.result = {"record": record, "decision": decision, "entry": entry}

result = st.session_state.get("result")
if result is not None:
    st.space("medium")
    record, entry = result["record"], result["entry"]
    llm = record.llm
    show_result(
        record, result["decision"],
        f"{llm.backend}/{llm.model}, {record.latency_s:.1f} s, {llm.input_tokens} input and "
        f"{llm.output_tokens} output tokens, audit entry {entry['entry_id'][:8]}",
    )  # fmt: skip

    # Feedback (FR-08): appended to logs/feedback.jsonl, linked to the audit entry.
    done = st.session_state.setdefault("feedback_done", set())
    if entry["entry_id"] in done:
        st.success("Thanks, your feedback was saved.")
    else:
        st.markdown("**Was this answer useful?**")
        comment = st.text_input("Comment (optional)", key=f"comment_{entry['entry_id']}")
        with st.container(horizontal=True, gap="small"):
            for rating, label, icon in (
                ("useful", "Useful", ":material/thumb_up:"),
                ("not_useful", "Not useful", ":material/thumb_down:"),
            ):
                if st.button(label, key=f"{rating}_{entry['entry_id']}", icon=icon):
                    app_logic.append_feedback(
                        app_logic.feedback_entry(entry["entry_id"], rating, comment)
                    )
                    done.add(entry["entry_id"])
                    st.rerun()

# --- Footer ----------------------------------------------------------------------------------------
st.html(
    f"""
<footer class="footer">
  <div class="cols">
    <div>
      <strong>About this prototype.</strong> {html.escape(generate.DISCLAIMER)} Every answer is
      logged locally with the passages, model and prompt version used, so it can be reviewed later.
    </div>
    <div>
      Method, evaluation results and code:<br>
      <a href="{app_logic.REPO_URL}" target="_blank" rel="noopener">github.com/SimoTursi/regulatory-qa-assistant</a>
    </div>
  </div>
</footer>
"""
)
