# 🎬 YouTube RAG Chat

Chat with any YouTube video. Paste a link, and ask questions about what is said in it. Answers come only from the video's transcript and include clickable timestamp links, so you can check every answer yourself.

Built with **LangChain**, **Groq**, **HuggingFace embeddings**, **Chroma** and **Streamlit**.

![App screenshot](docs/screenshot.png)

## Features

- Paste any YouTube URL (with captions) and start chatting
- Answers are grounded in the transcript; if the answer isn't in the video, the app says so instead of guessing
- Clickable source timestamps that open the video at the right moment
- Follow-up questions work ("tell me more about the second one") thanks to question rewriting with chat history
- Videos are indexed once and cached locally, so reopening a video is instant
- Video thumbnail in the sidebar
- Completely free to run: Groq free tier for the LLM, local embeddings, local vector database

## How it works

```
YouTube URL
   ↓  extract video ID
Transcript (youtube-transcript-api)
   ↓  join snippets, split into ~1000-character chunks (150 overlap), keep start timestamps
Chunks with metadata
   ↓  embed with all-MiniLM-L6-v2 (runs locally)
Chroma vector store (HNSW index, saved to disk)

Question
   ↓  rewrite into a standalone question using chat history
   ↓  retrieve top 5 chunks
   ↓  prompt + chunks + history → Groq LLM
Answer + timestamp sources
```

**Indexing** happens once per video. **Querying** only reads from the saved database, so it never needs to contact YouTube again.

## Tech stack

| Part | Choice |
|---|---|
| Orchestration | LangChain (LCEL) |
| LLM | Groq, `openai/gpt-oss-20b` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector store | Chroma (HNSW index), one collection per video |
| Transcripts | `youtube-transcript-api` |
| UI | Streamlit |

## Project structure

```
app.py            Streamlit UI
rag_core.py       RAG engine: indexing, retrieval, prompts, question rewriting
ingest.py         URL parsing, transcript fetching, chunking with timestamps
rag_app3.py       Command-line version of the chat
rag_chain.py      Early single-video chain (kept from development)
build_index.py    Early indexing script (kept from development)
test_setup.py     Environment sanity check
```

## Setup

You need Python 3.10 or newer and a free Groq API key from [console.groq.com](https://console.groq.com).

**1. Clone the repo**

```bash
git clone https://github.com/Kranti-1024/youtube-rag-chat.git
cd youtube-rag-chat
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

This installs PyTorch through `sentence-transformers`, so the first install is large and can take several minutes.

**4. Add your API key**

Copy `.env.example` to `.env` and put your key in it:

```text
GROQ_API_KEY=your_key_here
```

**5. Run the app**

```bash
streamlit run app.py
```

Paste a YouTube URL in the sidebar, click **Load video**, and start asking questions. The first run downloads the embedding model (about 90 MB), and indexing a new video takes a short while.

To use the terminal version instead, run `python rag_app3.py`.

## Example questions

- "Which topics does the video cover?"
- "What does the speaker say about X?"
- "Tell me more about the second one" (a follow-up)

## Known limitations

- **Only videos with captions work.** Videos with transcripts disabled will show an error.
- **Questions about durations, counts or structure can be unreliable.** The model sees only 5 chunks, and a chunk's timestamp marks where it begins, not where a topic starts or ends. Answers about *what was said* are far more trustworthy than numbers derived from timestamps, so check the source links.
- **Source links show retrieved chunks, not only the ones the answer used.**
- **Retrieval isn't perfect on vague questions.** Specific wording retrieves better than general wording.
- **Auto-generated captions contain mistakes**, and answers can inherit them.
- **Chat memory covers the last few messages only**, and resets when you load a new video.
- **Deployment to cloud hosts may fail**, because YouTube often blocks transcript requests from cloud IP addresses. The app is designed to run locally.
- **Groq model names change over time.** If `openai/gpt-oss-20b` is no longer available, pick a current model from the Groq console and update it in `rag_core.py`.

## Ideas for improvement

- Compare other embedding models (for example `bge-small-en-v1.5`) and MMR retrieval
- Structured output so the model reports exactly which excerpts it used
- An embedded video player that jumps to a source timestamp
- Support for playlists and multiple videos in one chat

## Acknowledgements

Built while learning LangChain from the CampusX playlist.
