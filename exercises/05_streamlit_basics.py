"""Exercise 05 · Streamlit basics: the four ideas the demo app is built on.

Run:  .venv/bin/python -m streamlit run exercises/05_streamlit_basics.py
Opens http://localhost:8501. No API, no model. Stop it with Ctrl+C in the terminal.

What to try, and what you should see:
1. RERUN. Type in the box and press Enter: the counter "script runs" goes up. Streamlit runs this
   whole file from top to bottom again after EVERY interaction (a click, a slider move...).
2. SESSION STATE. Click "Add one" a few times: the score is remembered across reruns, because it
   lives in st.session_state (a dict that survives reruns). A normal variable would reset to 0.
3. CACHE. The "slow loading" (2 seconds) happens only on the first run: @st.cache_resource keeps
   the result. In the real app this is how the embedding model is loaded once, not per question.
4. CALLBACKS. The example buttons fill the text box through on_click, which runs BEFORE the
   rerun: that is the only clean way to change a widget's value from another widget.
"""

import time

import streamlit as st

st.title("Streamlit basics")

# --- 1. Rerun: everything below runs again on each interaction --------------------------------------
st.session_state.setdefault("runs", 0)
st.session_state.runs += 1
st.caption(f"Script runs so far: {st.session_state.runs}")


# --- 3. Cache: expensive things once per server, not once per rerun -------------------------------
@st.cache_resource
def load_slow_thing():
    time.sleep(2)  # stands for loading an embedding model (a few seconds, hundreds of MB)
    return {"loaded_at": time.strftime("%H:%M:%S")}


thing = load_slow_thing()
st.write(f"Slow thing loaded at {thing['loaded_at']} (stays the same on later reruns)")

# --- 2. Session state: values that must survive reruns --------------------------------------------
st.session_state.setdefault("score", 0)
if st.button("Add one"):
    st.session_state.score += 1
st.write(f"Score: {st.session_state.score}")


# --- 4. Callbacks: one widget sets another widget's value --------------------------------------
def fill(text: str) -> None:
    st.session_state.question = text  # "question" is the text box's key


for example in ("What is an audit trail?", "Who signs the consent form?"):
    st.button(example, on_click=fill, args=(example,))

question = st.text_input("Question", key="question")
if question:
    st.success(f"You asked: {question}")

# Exercise for you: move the counter of step 1 below the button of step 2. Does the number shown
# change? (It does not: the whole script reruns anyway; order only changes what is drawn where.)
