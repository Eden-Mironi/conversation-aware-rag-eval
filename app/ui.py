"""Streamlit chat UI for the conversation-aware RAG app."""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Accessibility RAG Assistant",
    page_icon="♿",
    layout="centered",
)

st.title("♿ Accessibility Standards Assistant")
st.caption("Powered by LangChain + Microsoft Foundry | Corpus: W3C WCAG 2.2, WAI-ARIA APG")

# ── Session state ─────────────────────────────────────────────────────────────

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")
    if st.button("New conversation"):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "This assistant uses a multi-turn RAG pipeline with query rewriting "
        "and summary memory to answer questions about web accessibility standards."
    )
    st.markdown("**Strategy:** S5 (best retrieval + summary memory)")

# ── Chat display ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Sources"):
                for c in msg["citations"]:
                    title = c.get("section_title") or c.get("chunk_id", "")
                    url = c.get("url", "")
                    if url:
                        st.markdown(f"- [{title}]({url})")
                    else:
                        st.markdown(f"- {title}")

# ── Input ─────────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask about web accessibility standards…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                resp = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                st.session_state.session_id = data["session_id"]
                answer = data["answer"]
                citations = data.get("citations", [])

                st.markdown(answer)
                if citations:
                    with st.expander("Sources"):
                        for c in citations:
                            title = c.get("section_title") or c.get("chunk_id", "")
                            url = c.get("url", "")
                            if url:
                                st.markdown(f"- [{title}]({url})")
                            else:
                                st.markdown(f"- {title}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                })
            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
