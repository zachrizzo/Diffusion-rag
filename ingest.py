import os
import uuid
from datetime import datetime
from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from schema import ExtractionPayload, ChatNEP
from vector_store import vector_store
from embeddings import embedder

# Load environment variables
load_dotenv()

# Initialize LLM with gpt-4o-mini
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0
)

# Use function_calling method for compatibility with Dict[str, Any] fields
structured_llm = llm.with_structured_output(ExtractionPayload, method="function_calling")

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

async def generate_nep_node(state: Dict[str, Any]):
    user_input = state.get("user_input", "")
    
    # Generate embedding if not present
    if "user_embedding" not in state:
        state["user_embedding"] = embedder.embed_query(user_input)
    
    user_embedding = state["user_embedding"]
    
    # 1. Context Retrieval
    existing_memories = []
    if user_embedding:
        existing_memories = vector_store.search(user_embedding, k=5)
    
    context_str = "\n".join([f"- {m.payload.summary} (ID: {m.segment_id})" for m in existing_memories])
    
    # 2. LLM Generation
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context_str}\n\nUser Input: {user_input}")
    ]
    
    try:
        payload: ExtractionPayload = await structured_llm.ainvoke(messages)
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

    if payload.intent == "correction":
        # Find what is being corrected
        # For prototype, we assume the context contains the fact being corrected
        # In a full system, we might need a second pass to identify the specific ID
        for mem in existing_memories:
            # Simple heuristic: if high overlap in entities or summary
            # This is a simplification.
            mem.deprecated = True
            mem.decay_rate = 0.9 # Bump decay
            vector_store.update_nep(mem)
            print(f"Deprecated NEP: {mem.segment_id}")

    # Store new NEP
    # Generate embedding for the summary
    nep_embedding = embedder.embed_query(payload.summary)
    vector_store.add_nep(new_nep, nep_embedding)
    
    # Persist (allow custom directory for bulk ingestion)
    save_directory = state.get("save_directory")
    if save_directory:
        vector_store.save(save_directory)
    else:
        vector_store.save()
    
    return {"generated_nep": new_nep, "extraction_payload": payload, "user_embedding": user_embedding}
