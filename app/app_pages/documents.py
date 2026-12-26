"""Page 2: the guidelines the assistant can read, by topic."""

from __future__ import annotations

import streamlit as st

from regqa.answer import app_logic

documents = app_logic.documents_by_topic()
st.title(":primary[The documents]")
st.write(
    f"The assistant reads only these {sum(map(len, documents.values()))} public guidelines. "
    "It does not search the web or any other source. Choose an area to see its documents."
)
tabs = st.tabs(
    [
        f":{color}-badge[{app_logic.TOPIC_NAMES[topic]}] {len(documents[topic])}"
        for topic, color in app_logic.TOPIC_COLORS.items()
    ]
)
for tab, topic in zip(tabs, app_logic.TOPIC_COLORS, strict=True):
    with tab:
        st.write(app_logic.TOPIC_MEANING[topic])
        docs = documents[topic]
        for start in range(0, len(docs), 2):  # two documents per row
            for column, doc in zip(st.columns(2), docs[start : start + 2], strict=False):
                draft = " :gray-badge[Draft]" if doc["status"] == "draft" else ""
                with column.container(border=True, height="stretch"):
                    st.markdown(f"**[{doc['title']}]({doc['landing_page']})**{draft}")
                    st.write(f"{doc['covers']}.")
                    st.caption(f"{doc['issuer']}, {doc['version']}")
