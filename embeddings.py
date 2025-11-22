import os
from typing import List
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Embedder:
    """
    OpenAI embeddings wrapper for defusion RAG system.

    IMPORTANT: Uses text-embedding-3-small (1536 dimensions).
    If switching from Ollama (nomic-embed-text, 768 dimensions),
    delete old FAISS index: rm data/index.faiss data/metadata.pkl
    """
    def __init__(self):
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.client = OpenAIEmbeddings(model=embedding_model)
        print(f"Initialized embeddings with model: {embedding_model}")

    def embed_query(self, text: str) -> List[float]:
        return self.client.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.client.embed_documents(texts)

# Global instance
embedder = Embedder()
