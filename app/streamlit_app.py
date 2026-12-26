"""The app: three pages with a menu at the top.

    make app        # opens http://localhost:8501

The pages are in app/app_pages/ and only draw the screen; the logic is in
src/regqa/answer/app_logic.py.
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from regqa.answer import app_logic, generate
from regqa.common import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")
st.set_page_config(layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/ask.py", title="Ask a question", icon=":material/search:", default=True),
        st.Page("app_pages/documents.py", title="Documents", icon=":material/description:"),
        st.Page("app_pages/how_to_use.py", title="How to use", icon=":material/help:"),
    ],
    position="top",
)
page.run()

st.divider()  # the same closing note on every page
st.caption(generate.DISCLAIMER)
st.caption(f"Questions are sent to an external AI service. [Method and code]({app_logic.REPO_URL})")
