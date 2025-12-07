from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nep_memory import EGDConfig, NEPIngestResult, NEPRetrieval, get_default_config
from nep_memory.models import Citation

from .service import EGDRAGService


class IngestRequest(BaseModel):
    user_id: str = Field(..., description="Stable user identifier")
    text: str
    citations: List[Citation] = Field(default_factory=list)


class IngestResponse(NEPIngestResult):
    pass


class RetrieveRequest(BaseModel):
    user_id: str
    query: str
    top_m: int = Field(default=8, ge=1, le=32)


class RetrieveResponse(BaseModel):
    results: List[NEPRetrieval]


class ResetResponse(BaseModel):
    deleted: int


config = get_default_config()
service = EGDRAGService(config)

app = FastAPI(title="EGD-RAG NEP API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "config": config.model_dump()}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    result = service.ingest(user_id=request.user_id, text=request.text, citations=request.citations)
    return IngestResponse(**result.model_dump())


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    results = service.retrieve(user_id=request.user_id, query=request.query, top_m=request.top_m)
    return RetrieveResponse(results=results)


@app.get("/neps")
def list_neps(user_id: Optional[str] = None):
    return service.list_neps(user_id=user_id)


@app.post("/reset", response_model=ResetResponse)
def reset() -> ResetResponse:
    deleted = service.reset()
    return ResetResponse(deleted=deleted)


@app.post("/prune")
def prune(threshold: float = 0.1) -> dict:
    removed = service.prune(threshold=threshold)
    return {"removed": removed}


def run():  # entry point for hatch script
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


__all__ = ["app"]
