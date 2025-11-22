import faiss
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
from schema import ChatNEP
from config import config

class VectorStore:
    def __init__(self, dimension: int = None):
        self.dimension = dimension
        self.index = None

        # ALWAYS use 768 dimensions for Ollama embeddings
        # (We always use Ollama embeddings regardless of chat model)
        if self.dimension is None:
            self.dimension = 768

        if self.dimension:
            self.index = faiss.IndexFlatL2(self.dimension)
        self.neps: Dict[str, ChatNEP] = {}
        self.id_map: Dict[int, str] = {} # FAISS ID -> NEP ID
        self.next_id = 0

    def add_nep(self, nep: ChatNEP, embedding: List[float]):
        dim = len(embedding)
        if self.index is None:
            self.dimension = dim
            self.index = faiss.IndexFlatL2(dim)
            print(f"[VectorStore] Initialized new FAISS index with dimension {dim}")
        elif dim != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: {dim} != {self.dimension}")

        vector = np.array([embedding], dtype=np.float32)
        self.index.add(vector)

        self.neps[nep.segment_id] = nep
        self.id_map[self.next_id] = nep.segment_id
        self.next_id += 1

        print(f"[VectorStore] Added NEP {nep.segment_id[:8]}... Total: {len(self.neps)} memories")

    def search(self, query_vector: List[float], k: int = 5) -> List[ChatNEP]:
        if self.index is None or self.index.ntotal == 0:
            return []
            
        vector = np.array([query_vector], dtype=np.float32)
        distances, indices = self.index.search(vector, k)
        
        results = []
        for idx in indices[0]:
            if idx != -1 and idx in self.id_map:
                nep_id = self.id_map[idx]
                results.append(self.neps[nep_id])
        
        return results

    def get_nep(self, nep_id: str) -> Optional[ChatNEP]:
        return self.neps.get(nep_id)

    def update_nep(self, nep: ChatNEP):
        if nep.segment_id in self.neps:
            self.neps[nep.segment_id] = nep

    def save(self, directory: str = "data"):
        import pickle
        import os

        if not os.path.exists(directory):
            os.makedirs(directory)

        if self.index is None:
            print("[VectorStore] No index to save (empty)")
            return

        # Save FAISS index
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))

        # Save metadata
        with open(os.path.join(directory, "metadata.pkl"), "wb") as f:
            pickle.dump({
                "neps": self.neps,
                "id_map": self.id_map,
                "next_id": self.next_id
            }, f)

        print(f"[VectorStore] Saved {len(self.neps)} memories to {directory}/")
            
    def load(self, directory: str = "data"):
        import pickle
        import os

        index_path = os.path.join(directory, "index.faiss")
        meta_path = os.path.join(directory, "metadata.pkl")

        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(index_path)
            self.dimension = self.index.d

            with open(meta_path, "rb") as f:
                data = pickle.load(f)
                self.neps = data["neps"]
                self.id_map = data["id_map"]
                self.next_id = data["next_id"]

            print(f"[VectorStore] Loaded {len(self.neps)} memories from {directory}/")
            return True
        else:
            print(f"[VectorStore] No existing index found at {directory}/")
            return False

# Global instance for simplicity in this prototype
vector_store = VectorStore()
# Try to load existing data
vector_store.load()
