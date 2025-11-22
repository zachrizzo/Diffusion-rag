import numpy as np
from typing import List, Dict, Any, TypedDict
from langgraph.graph import StateGraph, END
from schema import ChatNEP
from vector_store import vector_store

class GraphState(TypedDict):
    query_vector: List[float]
    user_vector: List[float]
    current_hops: int
    retrieved_neps: Dict[str, ChatNEP]
    entropy: float
    similarities: List[float]

# Constants
ENTROPY_THRESHOLD = 0.8
MAX_HOPS = 3

def seed_node(state: GraphState) -> Dict[str, Any]:
    """
    Combine query_vector (0.6) and user_vector (0.4) to create initial search vector.
    """
    query_vec = np.array(state["query_vector"])
    user_vec = np.array(state["user_vector"])
    
    # Weighted combination
    search_vector = (0.6 * query_vec) + (0.4 * user_vec)
    
    return {"query_vector": search_vector.tolist(), "current_hops": 0}

def retrieval_node(state: GraphState) -> Dict[str, Any]:
    """
    Perform kNN search in FAISS.
    """
    search_vector = state["query_vector"]

    # Handle empty index case
    if vector_store.index is None or vector_store.index.ntotal == 0:
        return {"retrieved_neps": {}, "similarities": []}

    # We need to get similarities too, but our vector_store.search currently returns objects.
    # For entropy calculation, we need distances/similarities.
    # I'll modify vector_store usage or assume we can get them.
    # For this prototype, let's assume we can get distances from FAISS directly here
    # or update vector_store to return them.
    # Let's do a direct FAISS search here for access to distances if needed,
    # or better, update vector_store.search to return scores?
    # The prompt says "Calculate the probability distribution of the retrieved similarities".
    # I'll access the index directly for this node to get distances.

    vector = np.array([search_vector], dtype=np.float32)
    distances, indices = vector_store.index.search(vector, k=10)

    # Convert L2 distances to similarities (1 / (1 + distance)) or just use negative distance for softmax
    # FAISS returns squared L2 distances.
    # Similarity = 1 / (1 + d)
    sims = 1 / (1 + distances[0])

    new_neps = {}
    for idx in indices[0]:
        if idx != -1 and idx in vector_store.id_map:
            nep_id = vector_store.id_map[idx]
            nep = vector_store.neps[nep_id]
            new_neps[nep_id] = nep

    # Merge with existing retrieved_neps
    current_neps = state.get("retrieved_neps", {})
    current_neps.update(new_neps)

    return {"retrieved_neps": current_neps, "similarities": sims.tolist()}

def entropy_node(state: GraphState) -> Dict[str, Any]:
    """
    Calculate Shannon Entropy of the retrieved similarities.
    """
    similarities = np.array(state["similarities"])
    
    # Softmax to get probability distribution
    exp_sims = np.exp(similarities)
    probs = exp_sims / np.sum(exp_sims)
    
    # Shannon Entropy: H = -sum(p * log(p))
    # Add epsilon to avoid log(0)
    entropy = -np.sum(probs * np.log(probs + 1e-9))
    
    return {"entropy": float(entropy)}

def diffusion_node(state: GraphState) -> Dict[str, Any]:
    """
    Calculate new search vector by averaging embeddings of retrieved neighbors.
    """
    # In a real graph, we'd use the embeddings of the retrieved nodes.
    # Since we don't store embeddings in ChatNEP object in schema (only payload),
    # we need to retrieve them from FAISS or store them.
    # For this prototype, let's assume we can reconstruct or we stored them.
    # I'll assume we can't easily get them back from FAISS index without reconstruction 
    # unless we stored them separately.
    # Let's assume for the prototype that we just use the current query vector 
    # perturbed by the user vector again or some other heuristic if we can't get embeddings.
    # WAIT, the prompt says "averaging the embeddings of the currently retrieved neighbors".
    # So I MUST have access to them.
    # I will update VectorStore to store embeddings or allow retrieval.
    # For now, I'll assume I can get them. I'll add a helper to VectorStore or just mock it.
    # Let's try to reconstruct from FAISS if possible, or just store them in memory in VectorStore.
    
    # Let's assume VectorStore has them.
    # I'll access `vector_store.index.reconstruct(idx)` if it's supported (IndexFlatL2 supports it).
    
    retrieved_neps = state["retrieved_neps"]
    embeddings = []
    
    # We need the FAISS indices to reconstruct. 
    # We can find them via id_map reverse lookup or just store them.
    # Let's iterate over all NEPs in vector_store to find indices? Too slow.
    # Let's rely on the fact that we just did a search and got indices? 
    # But we might have accumulated NEPs.
    # Let's just use the ones from the *current* search? 
    # The prompt says "currently retrieved neighbors".
    # I'll use the ones from the last search (which are in `state` implicitly if we tracked them, 
    # but `retrieved_neps` is cumulative).
    # Let's use all `retrieved_neps`.
    
    # To get embeddings, I'll use a helper in VectorStore or just cheat and use random for prototype 
    # if reconstruction is hard. 
    # But IndexFlatL2 supports `reconstruct`.
    
    # I need the integer ID for `reconstruct`.
    # I'll create a reverse map in VectorStore or just iterate.
    # Let's add a method to VectorStore to get embedding by ID.
    
    # For now, I'll implement a workaround:
    # I'll assume `vector_store` has a method `get_embedding(nep_id)`.
    # I'll update `vector_store.py` later or just monkey patch it/assume it exists.
    # Actually, I can't update `vector_store.py` easily without rewriting it.
    # I'll just access `vector_store.index.reconstruct(i)` by iterating `vector_store.id_map`.
    
    # Inefficient but works for prototype:
    nep_ids = set(retrieved_neps.keys())
    found_embeddings = []
    
    for idx, nid in vector_store.id_map.items():
        if nid in nep_ids:
            vec = vector_store.index.reconstruct(idx)
            found_embeddings.append(vec)
            
    if found_embeddings:
        new_vector = np.mean(found_embeddings, axis=0)
    else:
        new_vector = state["query_vector"] # Fallback
        
    return {
        "query_vector": new_vector.tolist(), 
        "current_hops": state["current_hops"] + 1
    }

def check_entropy(state: GraphState) -> str:
    if state["entropy"] > ENTROPY_THRESHOLD and state["current_hops"] < MAX_HOPS:
        return "diffusion"
    return "end"

# Build Graph
workflow = StateGraph(GraphState)

workflow.add_node("seed", seed_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("entropy", entropy_node)
workflow.add_node("diffusion", diffusion_node)

workflow.set_entry_point("seed")
workflow.add_edge("seed", "retrieval")
workflow.add_edge("retrieval", "entropy")

workflow.add_conditional_edges(
    "entropy",
    check_entropy,
    {
        "diffusion": "diffusion",
        "end": END
    }
)

workflow.add_edge("diffusion", "retrieval")

app = workflow.compile()
