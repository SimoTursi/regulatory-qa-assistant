"""Page 1, the tool: a chat. Each answer has its sources and the decision of the user."""

from __future__ import annotations

import streamlit as st

from regqa.answer import app_logic, generate, retrieve

PLACEHOLDER = "Ask about medicine regulations, in English"


@st.cache_resource(show_spinner="Loading the guidelines (only the first time)...")
def search():
    return retrieve.build_retriever()


@st.cache_resource
def backend():
    return generate.get_backend()


def send(question: str) -> None:
    st.session_state.pending = question


def new_chat() -> None:
    st.session_state.turns = []


def show_question(question: str) -> None:
    with st.container(horizontal_alignment="right"):
        st.container(border=True, width="content").write(question)


def show_answer(record: generate.AnswerRecord) -> None:
    if record.status == "answered":
        st.markdown("\n".join(app_logic.statement_lines(record)))
    elif record.status == "not_covered":
        st.info(generate.NOT_COVERED)
    else:
        st.error(record.render())
    if record.gaps and record.status in ("answered", "not_covered"):
        st.warning("\n".join(f"- {gap}" for gap in record.gaps), title=app_logic.GAPS_TITLE)


def show_sources(record: generate.AnswerRecord) -> None:
    st.markdown("**Sources.** Open them to check the answer.")
    for card in app_logic.passage_cards(record):
        with st.expander(card["heading"] + (" :green-badge[Cited]" if card["cited"] else "")):
            st.caption(card["title"])
            st.write(card["text"])
            if card["link"]:
                st.link_button(card["link_label"], card["link"])


def show_decision(entry_id: str) -> None:
    saved = app_logic.current_decision(entry_id)
    if saved:
        name, color = app_logic.DECISIONS[saved["decision"]], saved["decision"]
        label = f"Your decision :{app_logic.DECISION_COLORS[color]}-badge[{name}]"
    else:
        label = "Your decision :gray-badge[Draft, not reviewed yet]"
    with st.expander(label, key=f"decide_{entry_id}"):
        if saved and st.session_state.get("revising") != entry_id:
            st.caption(f"Recorded by {saved['reviewer']} on {saved['timestamp_utc'][:16]} UTC")
            if saved["note"]:
                st.text(saved["note"])
            if st.button("Change decision", key=f"revise_{entry_id}"):
                st.session_state.revising = entry_id
                st.rerun()
            return
        with st.form(f"decision_{entry_id}", border=False):
            choice_side, note_side = st.columns([3, 8], gap="large")
            choice = choice_side.radio(
                "Decision", list(app_logic.DECISIONS), index=None,
                format_func=app_logic.DECISIONS.get, key=f"choice_{entry_id}",
            )  # fmt: skip
            reviewer = choice_side.text_input(
                "Your initials", st.session_state.get("initials", ""), max_chars=20,
                key=f"reviewer_{entry_id}",
            )  # fmt: skip
            note = note_side.text_area(
                "Note (required unless you confirm)", key=f"note_{entry_id}", height=175
            )
            submitted = st.form_submit_button("Save decision", type="primary")
        if submitted:
            try:
                decision = app_logic.decision_entry(entry_id, choice, reviewer, note)
            except ValueError as err:
                st.error(str(err))
                return
            app_logic.append_decision(decision)
            st.session_state.initials = decision["reviewer"]
            st.session_state.pop("revising", None)
            st.rerun()


def show_turn(record: generate.AnswerRecord, entry: dict) -> None:
    show_question(record.question)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        answer_side, source_side = st.columns([3, 2], gap="large")
        with answer_side:
            show_answer(record)
        with source_side:
            if len(record.passages):
                show_sources(record)
        if record.status in ("answered", "not_covered"):  # an error leaves nothing to decide on
            show_decision(entry["entry_id"])


# --- The page --------------------------------------------------------------------------------------
turns = st.session_state.setdefault("turns", [])
pending = st.session_state.pop("pending", None)

if not turns and not pending:  # empty chat: the message box is in the middle of the page
    _, middle, _ = st.columns([1, 4, 1])
    with middle:
        st.space("large")
        st.title(":primary[Regulatory Q&A assistant]", text_alignment="center")
        st.markdown(
            "Answers only from 24 public EMA, European Commission, FDA and ICH guidelines, "
            "always with the source.",
            text_alignment="center",
        )
        question = st.chat_input(PLACEHOLDER, key="first_question", height=110)
        st.markdown("**Try an example.** One for each kind of answer:")
        for column, example in zip(st.columns(3), app_logic.EXAMPLES, strict=True):
            color, name, appears, text = example
            with column.container(border=True, height="stretch"):
                st.markdown(f":{color}-badge[{name}]  \n{appears}")
                st.button(text, on_click=send, args=(text,), width="stretch", wrap=True)
else:
    st.button("New chat", icon=":material/add:", on_click=new_chat)
    for record, entry in turns:
        show_turn(record, entry)
    question = st.chat_input(PLACEHOLDER, key="next_question")  # fixed at the bottom of the page
    if pending:
        show_question(pending)
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            with st.spinner("Searching the guidelines and writing the answer..."):
                turns.append(app_logic.run_question(pending, search(), backend()))
        st.rerun()  # draw the page again, now with the answer

if question and question.strip():
    send(question.strip())
    st.rerun()
