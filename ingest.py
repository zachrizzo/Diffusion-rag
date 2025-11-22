import os
import uuid
from datetime import datetime
from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from schema import ExtractionPayload, ChatNEP
from vector_store import vector_store
from embeddings import embedder
from config import config

# Load environment variables
load_dotenv()

# Initialize LLM from global config
llm = config.get_llm()

# Initialize structured LLM if supported/needed
# For OpenAI/Anthropic, we use structured output.
# For Ollama, we typically use the OllamaExtractor, but we initialize this just in case
# or for engines that support it.
try:
    # Use function_calling method for compatibility with Dict[str, Any] fields
    structured_llm = llm.with_structured_output(ExtractionPayload, method="function_calling")
except Exception as e:
    print(f"[Ingest] Warning: Could not initialize structured LLM (might be expected for Ollama): {e}")
    structured_llm = None

SYSTEM_PROMPT = """You are an expert Knowledge Graph Engineer specializing in memory extraction.

CRITICAL INSTRUCTIONS for the 'summary' field:
- Include ALL specific details: names, places, organizations, dates, numbers
- Use concrete terms, NOT generic descriptions
- Examples:
  ✅ GOOD: "User's name is Alex, lives in Seattle, works as software engineer"
  ❌ BAD: "User shares name, residence, and profession"

  ✅ GOOD: "User prefers Italian food, especially from Mario's Restaurant"
  ❌ BAD: "User expresses food preference"

Extract structured data from the user input:
1. **Entities**: Extract ALL named entities (people, places, organizations, etc.)
2. **Facts**: Create specific, detailed facts with high confidence scores
3. **Relationships**: Map connections between entities
4. **Intent**: Determine the intent (sharing_info, correction, query, preference, etc.)
5. **Importance**: Rate 1-10 based on uniqueness and relevance

If the user is correcting a previous fact, mark intent as 'correction'.
"""

async def generate_nep_node(state: Dict[str, Any], custom_extractor=None, custom_embedder=None):
    user_input = state.get("user_input", "")
    
    # Use custom embedder if provided, otherwise default
    current_embedder = custom_embedder if custom_embedder else embedder
    
    # Generate embedding if not present
    if "user_embedding" not in state:
        state["user_embedding"] = current_embedder.embed_query(user_input)
    
    user_embedding = state["user_embedding"]
    
    # 1. Context Retrieval
    existing_memories = []
    if user_embedding:
        # Note: vector_store.search uses the global index. 
        # If using a custom embedder with different dimensions (e.g. Ollama 768 vs OpenAI 1536),
        # the global vector_store might not be compatible if it was initialized with different dims.
        # However, bulk_ingest_msc.py handles this by initializing a separate vector_store instance
        # if needed, but here we are importing the global one.
        # To fix this properly for bulk ingestion with custom vector store, we should also allow 
        # injecting the vector_store.
        
        # For now, let's assume the caller (bulk_ingest) has set up the global vector_store 
        # or we inject it too. Let's add custom_vector_store support.
        current_vector_store = state.get("vector_store", vector_store)
        
        if current_vector_store.index is not None:
            try:
                existing_memories = current_vector_store.search(user_embedding, k=5)
            except Exception as e:
                print(f"Warning: Context retrieval failed (likely dimension mismatch or empty index): {e}")
                existing_memories = []
    
    context_str = "\n".join([f"- {m.payload.summary} (ID: {m.segment_id})" for m in existing_memories])
    
    # 2. Extraction (LLM Generation)
    try:
        if custom_extractor:
            # Use custom extractor (e.g. Ollama)
            # It should have an .extract(text) method returning ExtractionPayload
            # We might need to pass context to it if it supports it, but OllamaExtractor 
            # currently just takes text. Let's append context to text for it?
            # Or just extract from input. The prompt in OllamaExtractor doesn't explicitly handle context yet.
            # Let's just pass the input for now to match current behavior, or append context.
            # Appending context is better for "correction" intent detection.
            full_input = f"Context:\n{context_str}\n\nUser Input: {user_input}"
            payload = custom_extractor.extract(full_input)
        else:
            # Use default OpenAI/Anthropic structured output
            # If structured_llm is None (e.g., after module reload or engine switch), reinitialize it
            current_structured_llm = structured_llm
            if current_structured_llm is None:
                # Reinitialize for current LLM
                try:
                    current_structured_llm = llm.with_structured_output(ExtractionPayload, method="function_calling")
                except Exception as e:
                    print(f"[Ingest] Error: Cannot initialize structured output for {config.engine}: {e}")
                    return {"error": f"Structured output not supported for {config.engine}"}
            
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Context:\n{context_str}\n\nUser Input: {user_input}")
            ]
            payload: ExtractionPayload = await current_structured_llm.ainvoke(messages)
            
    except Exception as e:
        # Fallback for parsing failure
        print(f"Extraction failed: {e}")
        # Return state with error or fallback
        return {"error": str(e)}

    # 3. Conflict Detection & Update Logic
    new_nep = ChatNEP(
        segment_id=str(uuid.uuid4()),
        decay_rate=0.1, # Default low decay
        payload=payload
    )

    current_vector_store = state.get("vector_store", vector_store)

    if payload.intent == "correction":
        # Find what is being corrected
        # For prototype, we assume the context contains the fact being corrected
        for mem in existing_memories:
            # Simple heuristic: if high overlap in entities or summary
            # This is a simplification.
            mem.deprecated = True
            mem.decay_rate = 0.9 # Bump decay
            current_vector_store.update_nep(mem)
            print(f"Deprecated NEP: {mem.segment_id}")

    # Store new NEP
    # Generate embedding for the summary
    nep_embedding = current_embedder.embed_query(payload.summary)
    current_vector_store.add_nep(new_nep, nep_embedding)
    
    # Persist (allow custom directory for bulk ingestion)
    save_directory = state.get("save_directory")
    if save_directory:
        current_vector_store.save(save_directory)
    else:
        current_vector_store.save()
    
    return {"generated_nep": new_nep, "extraction_payload": payload, "user_embedding": user_embedding}
