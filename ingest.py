from urllib.parse import urlparse, parse_qs

def extract_video_id(url: str) -> str:
    parsed = urlparse(url)

    # Short links: https://youtu.be/VIDEO_ID
    if parsed.hostname == "youtu.be":
        return parsed.path.lstrip("/")

    # Normal links: https://www.youtube.com/watch?v=VIDEO_ID
    if parsed.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
        return parse_qs(parsed.query)["v"][0]

    raise ValueError("Not a recognised YouTube URL")

from youtube_transcript_api import YouTubeTranscriptApi

def fetch_transcript(video_id: str, languages=("en",)):
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id, languages=list(languages))
    return transcript

def build_full_text(transcript):
    full_text = ""
    offsets = []   # character position where each snippet starts
    times = []     # start time (seconds) of each snippet

    for snippet in transcript:
        offsets.append(len(full_text))
        times.append(snippet.start)
        full_text += " ".join(snippet.text.split()) + " "

    return full_text, offsets, times

from bisect import bisect_right
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_transcript(transcript, video_id):
    full_text, offsets, times = build_full_text(transcript)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )

    docs = splitter.create_documents(
        [full_text],
        metadatas=[{"video_id": video_id}],
    )

    for doc in docs:
        position = doc.metadata["start_index"]
        snippet_number = bisect_right(offsets, position) - 1
        doc.metadata["start_time"] = int(times[snippet_number])

    return docs

if __name__ == "__main__":
    url = "https://youtu.be/JmR5zS42Bt8"
    video_id = extract_video_id(url)
    transcript = fetch_transcript(video_id)

    docs = chunk_transcript(transcript, video_id)

    print("Total chunks:", len(docs))
    print("Average length:", sum(len(d.page_content) for d in docs) // len(docs))

    for doc in docs[:3]:
        print("-" * 60)
        print("Metadata:", doc.metadata)
        print(f"Link: https://youtu.be/{video_id}?t={doc.metadata['start_time']}")
        print(doc.page_content)