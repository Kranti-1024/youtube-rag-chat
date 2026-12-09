from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from ingest_1 import extract_video_id, fetch_transcript, chunk_transcript

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def get_vectorstore(video_id):
    return Chroma(
        collection_name=f"yt_{video_id}",
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )

def ensure_indexed(url):
    video_id = extract_video_id(url)
    vectorstore = get_vectorstore(video_id)

    if vectorstore.get(limit=1)["ids"]:
        print("Already indexed, skipping.")
    else:
        print("Indexing video...")
        transcript = fetch_transcript(video_id)
        docs = chunk_transcript(transcript, video_id)
        vectorstore.add_documents(
            docs, ids=[f"{video_id}_{i}" for i in range(len(docs))]
        )
        print(f"Stored {len(docs)} chunks.")

    return video_id, vectorstore

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a YouTube video using only the transcript "
     "excerpts provided. Mention timestamps (in seconds) when useful. "
     "If the answer is not in the excerpts, reply with exactly the single "
     "word NOT_FOUND and nothing else."),
    MessagesPlaceholder("chat_history"),
    ("human",
     "Transcript excerpts:\n{context}\n\nQuestion: {question}"),
])

llm = ChatGroq(model="openai/gpt-oss-20b")


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the "
     "question so it can be understood without the chat history. Do NOT "
     "answer it. If it is already a standalone question, return it "
     "unchanged. Return only the question.
     "Only state facts that are explicitly written in the excerpts. Do not "
    "estimate durations, counts or section boundaries from timestamps. "),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

answer_chain = prompt | llm | StrOutputParser()

def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['start_time']}s] {d.page_content}" for d in docs
    )

def is_unanswered(answer):
    return "NOT_FOUND" in answer

def ask(question, video_id, vectorstore, chat_history):
    if chat_history:
        standalone = rewrite_chain.invoke(
            {"question": question, "chat_history": chat_history}
        )
    else:
        standalone = question

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(standalone)

    answer = answer_chain.invoke({
        "context": format_docs(docs),
        "question": question,
        "chat_history": chat_history,
    })
    return answer, docs, standalone

if __name__ == "__main__":
    url = input("YouTube URL: ")
    video_id, vectorstore = ensure_indexed(url)
    chat_history = []

    while True:
        question = input("\nAsk a question (or 'quit'): ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        answer, docs, standalone = ask(question, video_id, vectorstore, chat_history)
        print(f"\n(searched for: {standalone})")

        if is_unanswered(answer):
            reply = "I couldn't find that in the video."
            print("\n" + reply)
        else:
            reply = answer
            print("\n" + reply)
            print("\nSources:")
            for t in sorted({d.metadata["start_time"] for d in docs}):
                print(f"  https://youtu.be/{video_id}?t={t}")

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=reply))
        chat_history = chat_history[-6:]