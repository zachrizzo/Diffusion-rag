import os
from typing import List
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from config import config

# Initialize the globally configured embedder
# ALWAYS uses Ollama embeddings (768-dim) regardless of chat model
embedder = config.get_embedder()

print(f"[Embedder] Using Ollama embeddings (768-dim) for all operations. Chat model: {config.engine}")
