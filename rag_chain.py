from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

VIDEO_ID = "JmR5zS42Bt8"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name=f"yt_{VIDEO_ID}",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['start_time']}s] {d.page_content}" for d in docs
    )

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a YouTube video using only the transcript "
     "excerpts provided. If the answer is not in the excerpts, say you don't "
     "know. Mention timestamps (in seconds) when useful."),
    ("human",
     "Transcript excerpts:\n{context}\n\nQuestion: {question}"),
])

llm = ChatGroq(model="openai/gpt-oss-20b")

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    question = "How much does Antigravity cost per month?"
    print(chain.invoke(question))