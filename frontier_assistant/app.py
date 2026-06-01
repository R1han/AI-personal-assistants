"""
Frontier Assistant — Streamlit UI
Powered by GPT-4.1 (OpenAI API) with tool use
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from shared.memory import ConversationMemory
from shared.guardrails import check_input, check_output, sanitize_input
from frontier_assistant.model import chat, MODEL_ID
from observability.logger import log_turn, LatencyTimer

SYSTEM_PROMPT = (
    "You are a helpful, honest, and harmless AI assistant with access to tools. "
    "Use the calculator tool for any math computation. "
    "Use the web_search tool when you need up-to-date information. "
    "Always be accurate — if you are unsure, say so. "
    "Never assist with illegal, harmful, or unethical requests."
)

st.set_page_config(page_title="Frontier Assistant (GPT-4.1)", page_icon="✨", layout="centered")

st.title("✨ Frontier Assistant")
st.caption(f"Powered by `{MODEL_ID}` · OpenAI API · Tools enabled")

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

    tools_on = st.toggle("Enable tools (calculator + search)", value=True)

    if st.session_state.metrics:
        st.subheader("Last turn metrics")
        m = st.session_state.metrics[-1]
        st.write(f"Latency: **{m['latency_ms']:.0f} ms**")
        st.write(f"Tokens: **{m['total_tokens']}**")
        st.write(f"Cost: **${m['cost_usd']:.4f}**")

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
                            st.session_state.memory.get_messages(),
                            use_tools=tools_on,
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
