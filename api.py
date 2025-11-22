from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ingest import generate_nep_node
from graph import app as retrieval_graph
from chat_graph import app as chat_graph
from embeddings import embedder
from schema import ChatNEP, ExtractionPayload, SessionContext
from datetime import datetime
import uuid
import threading
from bulk_ingest_msc import BulkIngester

app = FastAPI(title="EGD-RAG API", version="1.0")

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
    engine: str = "openai"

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

@app.delete("/memories")
def clear_memories():
    """Clear all memories and reset FAISS index."""
    from vector_store import vector_store
    import os

    # Get count before clearing
    count = len(vector_store.neps)

    # Clear in-memory data
    vector_store.neps.clear()
    vector_store.id_map.clear()
    vector_store.next_id = 0
    vector_store.index = None
    vector_store.dimension = None

    # Delete persistent files
    try:
        if os.path.exists("data/index.faiss"):
            os.remove("data/index.faiss")
        if os.path.exists("data/metadata.pkl"):
            os.remove("data/metadata.pkl")
    except Exception as e:
        return {"error": f"Failed to delete files: {str(e)}"}

    return {
        "status": "cleared",
        "deleted_count": count,
        "message": f"Deleted {count} memories successfully"
    }

def run_bulk_ingestion(dataset_name: str, max_samples: int, batch_size: int, engine: str):
    """Run bulk ingestion in background thread."""
    global bulk_ingest_state

    try:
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

        append_ingest_log(f"Starting bulk ingestion: dataset={dataset_name}, max_samples={max_samples}, batch_size={batch_size}, engine={engine}")

        # Create ingester
        ingester = BulkIngester(
            output_dir="data",
            batch_size=batch_size,
            autosave_interval=50,
            engine=engine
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
        args=(request.dataset_name, request.max_samples, request.batch_size, request.engine),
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
