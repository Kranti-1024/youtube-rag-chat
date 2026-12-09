from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from ingest_1 import extract_video_id, fetch_transcript, chunk_transcript

url = "https://youtu.be/JmR5zS42Bt8"
video_id = extract_video_id(url)
transcript = fetch_transcript(video_id)
docs = chunk_transcript(transcript, video_id)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name=f"yt_{video_id}",
    persist_directory="chroma_db",
    ids=[f"{video_id}_{i}" for i in range(len(docs))],
)

print("Stored chunks:", len(docs))

query = "Rick Clips, Netflix documentaries, pixelated explainers, Roblox meme, Zack D Films, Fern, Zelva Studio"
results = vectorstore.similarity_search_with_score(query, k=8)

for doc, score in results:
    print(f"{score:.3f} | {doc.metadata['start_time']}s | {doc.page_content[:80]}")

