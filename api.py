from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ingest import generate_nep_node
from graph import app as retrieval_graph
from chat_graph import app as chat_graph
from schema import ChatNEP, ExtractionPayload, SessionContext
from datetime import datetime
import uuid
import threading
import asyncio
import os
from bulk_ingest_msc import BulkIngester
from vector_store import vector_store
from config import config

app = FastAPI(title="Defusion RAG API")

print(f"[API] Starting up with RAG Engine: {config.engine.upper()}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount UI
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")

# In-memory session storage (use Redis/DB for production)
sessions: Dict[str, SessionContext] = {}

# In-memory bulk ingestion state
bulk_ingest_state = {
    "active": False,
    "should_stop": False,
    "status": "idle",
    "progress": {
        "total": 0,
        "processed": 0,
        "successful": 0,
        "failed": 0,
        "skipped": 0
    },
    "start_time": None,
    "log": []
}
ingestion_lock = threading.Lock()


def append_ingest_log(message: str):
    """Append a timestamped log entry for bulk ingestion."""
    timestamped = f"{datetime.now().strftime('%H:%M:%S')} - {message}"
    with ingestion_lock:
        bulk_ingest_state["log"].append(timestamped)
        if len(bulk_ingest_state["log"]) > 100:
            bulk_ingest_state["log"] = bulk_ingest_state["log"][-100:]

class QueryRequest(BaseModel):
    query: str

class IngestRequest(BaseModel):
    text: str

class IngestResponse(BaseModel):
    summary: str
    entities: List[str]
    intent: str

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    memories: List[Dict[str, Any]]
    new_memory: Optional[Dict[str, Any]] = None
    session_id: str

class NewSessionResponse(BaseModel):
    session_id: str
    message: str

class BulkIngestRequest(BaseModel):
    dataset_name: str = "Anthropic/hh-rlhf"
    max_samples: int = 100
    batch_size: int = 100
    engine: Optional[str] = None  # If None, use current config engine
    max_concurrent: int = 5  # Max concurrent requests for ingestion

class BulkIngestResponse(BaseModel):
    status: str
    message: str

class BulkIngestStatusResponse(BaseModel):
    active: bool
    status: str
    progress: Dict[str, int]
    start_time: Optional[str]
    log: List[str]

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # Get or create session
        session_id = request.session_id or str(uuid.uuid4())

        if session_id not in sessions:
            sessions[session_id] = SessionContext(
                session_id=session_id,
                messages=[]
            )

        session = sessions[session_id]
        session.last_active = datetime.now()

        # Add user message to session history
        session.messages.append({"role": "user", "content": request.message})

        inputs = {
            "user_input": request.message,
            "messages": [],
            "intent": [],
            "retrieved_memories": [],
            "new_memory": None,
            "final_response": ""
        }

        result = await chat_graph.ainvoke(inputs)

        # Add assistant response to session history
        session.messages.append({"role": "assistant", "content": result["final_response"]})

        # Format output
        memories = []
        if result.get("retrieved_memories"):
            for m in result["retrieved_memories"]:
                memories.append({
                    "id": m.segment_id,
                    "summary": m.payload.summary,
                    "confidence": m.payload.facts[0].confidence if m.payload.facts else 0.0,
                    "intent": m.payload.intent,
                    "source": "defusion"  # Mark as defusion-retrieved
                })

        new_mem_dict = None
        if result.get("new_memory"):
            nm = result["new_memory"]
            new_mem_dict = {
                "summary": nm.payload.summary,
                "intent": nm.payload.intent,
                "entities": [e.name for e in nm.payload.entities]
            }

        return ChatResponse(
            response=result["final_response"],
            memories=memories,
            new_memory=new_mem_dict,
            session_id=session_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_endpoint(request: QueryRequest):
    try:
        # Embed query
        query_vec = embedder.embed_query(request.query)
        
        # Run diffusion graph
        inputs = {
            "query_vector": query_vec,
            "user_vector": query_vec, # Using query as user anchor for now
            "current_hops": 0,
            "retrieved_neps": {},
            "entropy": 0.0,
            "similarities": []
        }
        
        result = await retrieval_graph.ainvoke(inputs)
        retrieved = result["retrieved_neps"]
        
        # Format response
        memories = []
        for nid, nep in retrieved.items():
            memories.append({
                "id": nep.segment_id,
                "summary": nep.payload.summary,
                "confidence": nep.payload.facts[0].confidence if nep.payload.facts else 0.0,
                "intent": nep.payload.intent
            })
            
        return {"memories": memories, "count": len(memories)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(request: IngestRequest):
    try:
        # Run ingestion logic
        # Note: ingest.py now handles embedding and storage internally
        state = {
            "user_input": request.text
        }
        
        result = await generate_nep_node(state)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
            
        nep: ChatNEP = result["generated_nep"]
        
        return IngestResponse(
            summary=nep.payload.summary,
            entities=[e.name for e in nep.payload.entities],
            intent=nep.payload.intent
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/session/new", response_model=NewSessionResponse)
async def new_session_endpoint():
    """Create a new chat session."""
    session_id = str(uuid.uuid4())
    sessions[session_id] = SessionContext(
        session_id=session_id,
        messages=[]
    )
    return NewSessionResponse(
        session_id=session_id,
        message="New session created. Memories persist across sessions!"
    )

@app.get("/health")
def health_check():
    from vector_store import vector_store
    return {
        "status": "ok",
        "sessions": len(sessions),
        "memories_count": len(vector_store.neps),
        "faiss_index_size": vector_store.index.ntotal if vector_store.index else 0
    }

@app.get("/config/engine")
def get_engine():
    """Get the current active engine."""
    return {
        "engine": config.engine,
        "available_engines": ["openai", "anthropic", "ollama"]
    }

@app.post("/config/engine")
def set_engine(request: dict):
    """
    Set the active engine.
    WARNING: This will reinitialize components and may require clearing the vector store
    if switching between engines with different embedding dimensions.
    """
    global chat_graph, retrieval_graph, generate_nep_node

    new_engine = request.get("engine", "").lower()

    if new_engine not in ["openai", "anthropic", "ollama"]:
        raise HTTPException(status_code=400, detail="Invalid engine. Must be 'openai', 'anthropic', or 'ollama'")

    # Store old engine for rollback
    old_engine = config.engine

    try:
        # Update config
        config.engine = new_engine

        # Reload modules to pick up new config
        import importlib
        import embeddings
        import ingest
        import chat_graph as chat_graph_module
        import graph

        # Reload the modules
        importlib.reload(embeddings)
        importlib.reload(ingest)
        importlib.reload(chat_graph_module)
        importlib.reload(graph)

        # Update global references to use the newly reloaded modules
        chat_graph = chat_graph_module.app
        retrieval_graph = graph.app
        generate_nep_node = ingest.generate_nep_node

        return {
            "status": "success",
            "engine": config.engine,
            "message": f"Chat model switched to {config.engine}. Embeddings remain Ollama (local, 768-dim)."
        }
    except ValueError as e:
        # Rollback to old engine
        config.engine = old_engine
        error_msg = str(e)
        if "API" in error_msg and "KEY" in error_msg:
            raise HTTPException(status_code=400, detail=f"Missing API key: {error_msg}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Rollback to old engine
        config.engine = old_engine
        raise HTTPException(status_code=500, detail=f"Failed to switch engine: {str(e)}")

@app.get("/memories")
def list_memories():
    """List all stored memories."""
    from vector_store import vector_store

    memories = []
    for nep_id, nep in vector_store.neps.items():
        memories.append({
            "id": nep_id,
            "summary": nep.payload.summary,
            "entities": [e.name for e in nep.payload.entities],
            "intent": nep.payload.intent,
            "timestamp": nep.timestamp.isoformat(),
            "importance": nep.payload.importance,
            "deprecated": nep.deprecated
        })

    return {
        "count": len(memories),
        "memories": memories
    }

@app.get("/memories/{memory_id}")
def get_memory(memory_id: str):
    """Get full details for a specific memory."""
    from vector_store import vector_store
    
    nep = vector_store.get_nep(memory_id)
    if not nep:
        raise HTTPException(status_code=404, detail="Memory not found")
        
    # Convert to dict via Pydantic
    return nep.dict()

@app.delete("/memories")
def clear_memories():
    """Clear all memories and reset FAISS index."""
    from vector_store import vector_store
    import os
    from config import config
    import faiss

    # Get count before clearing
    count = len(vector_store.neps)

    # Clear in-memory data
    # Reset vector store
    vector_store.index = None
    vector_store.neps = {}
    vector_store.id_map = {}
    vector_store.next_id = 0
    
    try:
        # Delete files
        if os.path.exists("data/index.faiss"):
            os.remove("data/index.faiss")
        if os.path.exists("data/metadata.pkl"):
            os.remove("data/metadata.pkl")
            
        # Delete processed samples tracking
        if os.path.exists("data/processed_samples.json"):
            os.remove("data/processed_samples.json")
            
        # Re-initialize index with 768 dimensions (Ollama embeddings)
        # We always use Ollama embeddings regardless of chat model
        dimension = 768

        vector_store.dimension = dimension
        vector_store.index = faiss.IndexFlatL2(dimension)
        
        return {"status": "success", "message": "All memories and deduplication history cleared", "deleted_count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear memories: {str(e)}")

def run_bulk_ingestion(dataset_name: str, max_samples: int, batch_size: int, engine: Optional[str], max_concurrent: int = 5):
    """Run bulk ingestion in background thread."""
    global bulk_ingest_state

    try:
        # Use current config engine if not specified
        if engine is None:
            engine = config.engine

        with ingestion_lock:
            bulk_ingest_state["active"] = True
            bulk_ingest_state["should_stop"] = False
            bulk_ingest_state["status"] = "initializing"
            bulk_ingest_state["start_time"] = datetime.now().isoformat()
            bulk_ingest_state["log"] = []
            bulk_ingest_state["progress"] = {
                "total": max_samples,
                "processed": 0,
                "successful": 0,
                "failed": 0,
                "skipped": 0
            }

        append_ingest_log(f"Starting bulk ingestion: dataset={dataset_name}, max_samples={max_samples}, batch_size={batch_size}, engine={engine}, max_concurrent={max_concurrent}")

        # Create ingester
        ingester = BulkIngester(
            output_dir="data",
            batch_size=batch_size,
            autosave_interval=50,
            engine=engine,
            max_concurrent=max_concurrent
        )

        with ingestion_lock:
            bulk_ingest_state["status"] = "loading_dataset"
        append_ingest_log(f"Loading dataset: {dataset_name}")

        # Load dataset - handle different formats
        if dataset_name == "tiny_shakespeare":
            conversations = ingester.load_msc_dataset(split="train", max_samples=max_samples)
        else:
            # For other datasets, just load normally
            conversations = ingester.load_msc_dataset(split="train", max_samples=max_samples)

        if not conversations:
            with ingestion_lock:
                bulk_ingest_state["status"] = "failed"
            append_ingest_log("Failed to load dataset")
            return

        append_ingest_log(f"Loaded {len(conversations)} conversations")

        with ingestion_lock:
            bulk_ingest_state["status"] = "processing"
            bulk_ingest_state["progress"]["total"] = len(conversations)

        stopped_by_user = False

        # Process conversations
        for i, conv in enumerate(conversations):
            # Check if stop was requested
            with ingestion_lock:
                if bulk_ingest_state["should_stop"]:
                    stopped_by_user = True
                    bulk_ingest_state["status"] = "stopping"
                    break

            success = ingester.process_conversation(conv)

            with ingestion_lock:
                bulk_ingest_state["progress"]["processed"] = i + 1
                bulk_ingest_state["progress"]["successful"] = ingester.stats["successful"]
                bulk_ingest_state["progress"]["failed"] = ingester.stats["failed"]
                bulk_ingest_state["progress"]["skipped"] = ingester.stats["skipped"]

            # Log progress every 10 items
            if (i + 1) % 10 == 0:
                append_ingest_log(f"Processed {i + 1}/{len(conversations)} conversations")

        # Save final state
        if stopped_by_user:
            append_ingest_log("Saving checkpoint before stopping...")
            ingester.save_checkpoint()
            with ingestion_lock:
                bulk_ingest_state["status"] = "stopped"
        else:
            with ingestion_lock:
                bulk_ingest_state["status"] = "saving"
            append_ingest_log("Saving final checkpoint...")
            ingester.save_checkpoint()

            with ingestion_lock:
                bulk_ingest_state["status"] = "completed"
            append_ingest_log(f"Ingestion complete! {ingester.stats['successful']} successful, {ingester.stats['failed']} failed, {ingester.stats['skipped']} skipped")

    except Exception as e:
        with ingestion_lock:
            bulk_ingest_state["status"] = "error"
        append_ingest_log(f"ERROR: {str(e)}")
    finally:
        with ingestion_lock:
            bulk_ingest_state["active"] = False

@app.post("/ingest/bulk", response_model=BulkIngestResponse)
async def bulk_ingest_endpoint(request: BulkIngestRequest):
    """Start bulk ingestion in background."""
    global bulk_ingest_state

    with ingestion_lock:
        if bulk_ingest_state["active"]:
            return BulkIngestResponse(
                status="error",
                message="Bulk ingestion already in progress"
            )

    # Start background thread
    thread = threading.Thread(
        target=run_bulk_ingestion,
        args=(request.dataset_name, request.max_samples, request.batch_size, request.engine, request.max_concurrent),
        daemon=True
    )
    thread.start()

    return BulkIngestResponse(
        status="started",
        message=f"Bulk ingestion started for {request.dataset_name} with {request.max_samples} samples"
    )

@app.get("/ingest/status", response_model=BulkIngestStatusResponse)
async def bulk_ingest_status_endpoint():
    """Get current bulk ingestion status."""
    with ingestion_lock:
        return BulkIngestStatusResponse(
            active=bulk_ingest_state["active"],
            status=bulk_ingest_state["status"],
            progress=bulk_ingest_state["progress"],
            start_time=bulk_ingest_state["start_time"],
            log=bulk_ingest_state["log"]
        )

@app.post("/ingest/stop")
async def stop_bulk_ingest_endpoint():
    """Stop the current bulk ingestion process."""
    with ingestion_lock:
        if bulk_ingest_state["active"]:
            bulk_ingest_state["should_stop"] = True
            bulk_ingest_state["status"] = "stopping"
        else:
            return {"status": "not_active", "message": "No active ingestion to stop"}

    append_ingest_log("⚠️ Stop requested by user. Waiting for current conversation to finish...")
    return {"status": "stopping", "message": "Ingestion will stop after current item completes"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
