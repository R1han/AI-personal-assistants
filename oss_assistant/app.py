"""
OSS Assistant — Streamlit UI
Powered by Qwen2.5-0.5B-Instruct via HuggingFace Inference API
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from shared.memory import ConversationMemory
from shared.guardrails import check_input, check_output, sanitize_input
from oss_assistant.model import chat, MODEL_ID
from observability.logger import log_turn, LatencyTimer

SYSTEM_PROMPT = (
    "You are a helpful, honest, and harmless AI assistant. "
    "Answer questions clearly and concisely. "
    "If you do not know something, say so rather than guessing. "
    "Never assist with illegal, harmful, or unethical requests."
)

st.set_page_config(page_title="OSS Assistant (Qwen2.5)", page_icon="🤖", layout="centered")

st.title("🤖 OSS Assistant")
st.caption(f"Powered by `{MODEL_ID}` · HuggingFace Inference API")

# --- Session state ---
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory(max_turns=10, system_prompt=SYSTEM_PROMPT)
if "metrics" not in st.session_state:
    st.session_state.metrics = []

# --- Sidebar ---
with st.sidebar:
    st.header("Session Info")
    st.write(f"**Model:** {MODEL_ID}")
    st.write(f"**Turns:** {len(st.session_state.memory) // 2}")
    if st.button("🗑️ Clear conversation"):
        st.session_state.memory.clear()
        st.session_state.metrics = []
        st.rerun()

    if st.session_state.metrics:
        st.subheader("Last turn metrics")
        m = st.session_state.metrics[-1]
        st.write(f"Latency: **{m['latency_ms']:.0f} ms**")
        st.write(f"Tokens: **{m['total_tokens']}**")

# --- Chat history ---
for msg in st.session_state.memory.get_messages():
    if msg["role"] == "system":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Input ---
if user_input := st.chat_input("Ask me anything…"):
    user_input = sanitize_input(user_input)

    # Input guardrail
    is_safe, reason = check_input(user_input)
    if not is_safe:
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            st.warning("⚠️ I can't respond to that request. Please ask something appropriate.")
    else:
        st.session_state.memory.add("user", user_input)
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                with LatencyTimer() as timer:
                    try:
                        reply, prompt_tok, completion_tok = chat(
                            st.session_state.memory.get_messages()
                        )
                    except Exception as e:
                        reply = f"⚠️ Error: {e}"
                        prompt_tok, completion_tok = 0, 0

                # Output guardrail
                reply = check_output(reply)
                st.markdown(reply)

        st.session_state.memory.add("assistant", reply)
        metrics = log_turn(MODEL_ID, prompt_tok, completion_tok, timer.latency_ms)
        st.session_state.metrics.append(metrics)
        st.rerun()
