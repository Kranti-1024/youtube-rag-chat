from dotenv import load_dotenv
import os

load_dotenv()

print("Key loaded:", os.getenv("GROQ_API_KEY") is not None)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
print("Imports OK")

llm = ChatGroq(model="openai/gpt-oss-20b")
print(llm.invoke("Say hello in one short sentence.").content)