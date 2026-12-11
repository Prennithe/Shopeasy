"""Streamlit interface for the ShopEasy policy support chatbot."""

from pathlib import Path

import streamlit as st

from rag_chatbot import PolicyRetriever, answer_query

POLICY_DIRECTORY = Path(__file__).parent / "policies"

st.set_page_config(page_title="ShopEasy Support", page_icon="🛍️")
st.title("ShopEasy Customer Support")
st.write("Ask about refunds, returns, delivery, cancellations, warranties, or payments.")

retriever = PolicyRetriever(POLICY_DIRECTORY)
if retriever.document_count == 0:
    st.warning(
        "No policy documents found. Add .txt or .md policy files to the "
        "`policies` folder to enable answers."
    )
else:
    st.caption(f"Using {retriever.document_count} policy document(s).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(f"`{source}`" for source in message["sources"]))

if prompt := st.chat_input("How can we help?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    response, sources = answer_query(prompt, retriever)
    with st.chat_message("assistant"):
        st.markdown(response)
        if sources:
            st.caption("Sources: " + ", ".join(f"`{source}`" for source in sources))
    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": sources}
    )
