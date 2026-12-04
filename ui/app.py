import uuid

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chat", page_icon="💬")
st.title("💬 Chat with your documents")
with st.sidebar:
    st.header("📄 Add documents")
    uploaded_file = st.file_uploader(
        "Upload a file", type=["txt", "pdf", "docx"]
    )
    if uploaded_file is not None and st.button("Ingest"):
        with st.spinner("Ingesting..."):
            response = requests.post(
                f"{API_URL}/ingest",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=300,
            )
        if response.ok:
            data = response.json()
            st.success(f"Ingested {data['chunks_ingested']} chunks from {data['filename']}")
        else:
            st.error(f"Failed: {response.text}")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def stream_answer(question: str):
    response = requests.post(
        f"{API_URL}/ask/stream",
        json={"question": question, "session_id": st.session_state.session_id},
        stream=True,
        timeout=120,
    )
    response.raise_for_status()
    for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
        if chunk:
            yield chunk


if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer = st.write_stream(stream_answer(question))
    st.session_state.messages.append({"role": "assistant", "content": answer})