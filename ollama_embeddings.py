"""
Ollama Embeddings Wrapper for Defusion RAG

Uses Ollama's nomic-embed-text model for local embeddings.
Compatible with the existing Embedder interface.
"""

import requests
from typing import List
import numpy as np


class OllamaEmbedder:
    """
    Ollama embeddings wrapper using nomic-embed-text model.

    Model: nomic-embed-text (768 dimensions)
    - Fast local embeddings
    - No API costs
    - Good quality for semantic search

    If you haven't pulled it yet, run:
    ollama pull nomic-embed-text
    """

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.dimension = 768  # nomic-embed-text dimensions
        print(f"[OllamaEmbedder] Initialized with model: {model}")
        print(f"[OllamaEmbedder] Embedding dimension: {self.dimension}")

        # Test connection
        try:
            self._test_connection()
        except Exception as e:
            print(f"[OllamaEmbedder] WARNING: Could not connect to Ollama: {e}")
            print(f"[OllamaEmbedder] Make sure Ollama is running and {model} is pulled")

    def _test_connection(self):
        """Test Ollama connection and model availability."""
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={
                "model": self.model,
                "prompt": "test"
            },
            timeout=10
        )
        if response.status_code != 200:
            raise ConnectionError(f"Ollama returned status {response.status_code}")

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.

        Args:
            text: Input text to embed

        Returns:
            List of floats (768 dimensions)
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={
                    "model": self.model,
                    "prompt": text
                },
                timeout=30
            )

            if response.status_code != 200:
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

            data = response.json()
            embedding = data.get("embedding")

            if not embedding:
                raise Exception("No embedding returned from Ollama")

            return embedding

        except requests.exceptions.Timeout:
            raise Exception("Ollama request timed out - model might be loading")
        except requests.exceptions.ConnectionError:
            raise Exception("Could not connect to Ollama - is it running?")
        except Exception as e:
            raise Exception(f"Embedding error: {str(e)}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple documents.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings (each 768 dimensions)
        """
        embeddings = []
        for text in texts:
            embedding = self.embed_query(text)
            embeddings.append(embedding)
        return embeddings

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension


# Global instance for compatibility
embedder = None

def init_ollama_embedder(model: str = "nomic-embed-text"):
    """Initialize the global Ollama embedder."""
    global embedder
    embedder = OllamaEmbedder(model=model)
    return embedder


if __name__ == "__main__":
    # Test the embedder
    print("Testing Ollama Embedder...")

    embedder = OllamaEmbedder()

    # Test single embedding
    text = "This is a test sentence for embedding."
    embedding = embedder.embed_query(text)

    print(f"\nTest text: '{text}'")
    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")

    # Test batch embedding
    texts = [
        "The cat sat on the mat.",
        "Machine learning is fascinating.",
        "I love programming with Python."
    ]

    embeddings = embedder.embed_documents(texts)
    print(f"\nBatch embedding test: {len(embeddings)} texts embedded")

    # Test similarity
    from scipy.spatial.distance import cosine
    sim = 1 - cosine(embeddings[0], embeddings[1])
    print(f"Similarity between text 1 and 2: {sim:.4f}")

    print("\n✅ Ollama Embedder test complete!")
