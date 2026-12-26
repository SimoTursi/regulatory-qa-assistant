"""Page 3: how to use the tool and how to read its results."""

from __future__ import annotations

import streamlit as st

from regqa.answer import app_logic, generate

STEPS = {
    "1. Ask": "Write a question in English and press Enter, or click an example. Say whether you mean "
    "the EU or the US: the rules can differ. Each question is separate: the assistant does not "
    "remember the previous ones.",
    "2. Read the answer": "Each statement ends with its document, section and page. If the "
    "guidelines do not cover the question, the assistant says so.",
    "3. Check the sources": "The passages are next to the answer: click one to read it. The ones used in the answer are "
    "marked :green-badge[Cited]. Open the original PDF to read more.",
    "4. Decide": "Open **Your decision** under the answer. Confirm the answer, mark it for correction or reject it. Add your initials, and a "
    "note if you do not confirm. The decision is saved on this computer.",
}

st.title(":primary[How to use the tool]")
st.write("The assistant finds the evidence and writes a draft. You check it and decide.")
for column, (name, text) in zip(st.columns(4), STEPS.items(), strict=True):
    with column.container(border=True, height="stretch"):
        st.subheader(name)
        st.write(text)

st.header("How to read an answer", divider="blue")
st.write("On the left, what appears on the page, with the same colours.")


def row(meaning: str, action: str):
    """One case: returns the left side, where the example is drawn."""
    with st.container(border=True):
        example, explanation = st.columns([4, 5], gap="large", vertical_alignment="center")
    explanation.markdown(f"**What it means.** {meaning}")
    explanation.markdown(f"**What to do.** {action}")
    return example


with row(
    "The assistant wrote this from the passage named in brackets.",
    "Read the passage. Does it say the same thing, for your region and your case?",
).container(border=True):
    st.markdown(
        "- Electronic records may be signed electronically.  \n  *[P1: EU GMP Annex 11, section 14, p. 4]*"
    )

row(
    "Green: the answer uses this passage.",
    "Check these passages first.",
).expander("P1: EU GMP Annex 11, section 14, p. 4 :green-badge[Cited]").write(
    "Here you read the original text of the passage."
)

row(
    "No label: the search found this passage, but the answer does not use it.",
    "Look at it if the answer seems incomplete.",
).expander("P2: FDA Part 11 Guidance, p. 7").write(
    "Here you read the original text of the passage."
)

row(
    "Yellow: the sources answer only a part of the question. Here you see what is missing.",
    "Ask about the missing part in a separate question.",
).warning("- The part of your question without an answer.", title=app_logic.GAPS_TITLE)

row(
    "Blue: there is no answer in the 5 passages found. The guidelines may still contain one.",
    "Try other words, then look at the Documents page.",
).info(generate.NOT_COVERED)

row(
    "Red: a technical error, or a citation that failed the automatic check. The answer is hidden.",
    "Read the passages, or ask again.",
).error("No reliable answer could be produced.")

row(
    "Your decision, after you save it: green, orange or red.",
    "Choose one for every answer. You can change it later.",
).markdown(
    " ".join(
        f":{app_logic.DECISION_COLORS[key]}-badge[{name}]"
        for key, name in app_logic.DECISIONS.items()
    )
)

st.header("Before you rely on an answer", divider="blue")
st.markdown(
    "- **Always read the source.** The tool checks that a cited passage exists, not that the "
    "statement says exactly the same thing.\n"
    "- **Do not enter confidential information.** The question is sent to an external AI service.\n"
    "- **The guidelines are a copy from 23 December 2026.** Newer versions may exist."
)
