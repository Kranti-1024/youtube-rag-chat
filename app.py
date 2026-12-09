import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from rag_core import ensure_indexed, ask, is_unanswered

st.set_page_config(page_title="YouTube RAG Chat", page_icon="🎬")
st.title("🎬 Chat with a YouTube video")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    url = st.text_input("YouTube URL")
    load = st.button("Load video")

if load and url:
    try:
        with st.spinner("Indexing video (first time can take a minute)..."):
            video_id, vectorstore = ensure_indexed(url)
        st.session_state.video_id = video_id
        st.session_state.vectorstore = vectorstore
        st.session_state.messages = []
    except Exception as e:
        st.error(f"Could not load this video: {e}")

if "video_id" not in st.session_state:
    st.info("Paste a YouTube URL in the sidebar and click **Load video**.")
    st.stop()

video_id = st.session_state.video_id
vectorstore = st.session_state.vectorstore

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        sources = m.get("sources", [])
        if sources:
            links = " · ".join(
                f"[{t}s](https://youtu.be/{video_id}?t={t})" for t in sources
            )
            st.markdown("Sources: " + links)

question = st.chat_input("Ask about the video")

if question:
    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in st.session_state.messages[-6:]
    ]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, docs, standalone = ask(question, video_id, vectorstore, history)

        if is_unanswered(answer):
            reply, sources = "I couldn't find that in the video.", []
        else:
            reply = answer
            sources = sorted({d.metadata["start_time"] for d in docs})

        st.markdown(reply)
        if sources:
            links = " · ".join(
                f"[{t}s](https://youtu.be/{video_id}?t={t})" for t in sources
            )
            st.markdown("Sources: " + links)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )

if "video_id" in st.session_state:
    with st.sidebar:
        st.video(f"https://youtu.be/{st.session_state.video_id}")