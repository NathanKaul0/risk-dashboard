import streamlit as st
from utils.gpt_client import stream_chat

def render_section_chat(section_key: str, system_prompt: str, context_summary: str):
    """
    Renders a persistent chat widget for a given dashboard section.
    section_key: unique string used for session state isolation.
    system_prompt: role & context for GPT.
    context_summary: injected once as first assistant context message.
    """
    hist_key = f"chat_history_{section_key}"
    if hist_key not in st.session_state:
        st.session_state[hist_key] = []

    st.markdown("#### Ask a follow-up question")

    # Render history
    for msg in st.session_state[hist_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask anything about this section…", key=f"input_{section_key}"):
        st.session_state[hist_key].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build message list: system + context + history
        messages = [
            {"role": "system", "content": system_prompt + "\n\nContext:\n" + context_summary},
        ] + st.session_state[hist_key]

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            for chunk in stream_chat(messages):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)

        st.session_state[hist_key].append({"role": "assistant", "content": full_response})