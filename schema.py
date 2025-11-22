from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime
from langchain_core.messages import BaseMessage

class Entity(BaseModel):
    name: str
    type: str = Field(..., description="Type of entity (person, pet, place, concept, etc.)")
    attributes: Dict[str, Any] = Field(default_factory=dict)

class Relationship(BaseModel):
    source: str
    relation: str
    target: str

class Fact(BaseModel):
    content: str
    confidence: float = Field(..., ge=0.0, le=1.0)

class ExtractionPayload(BaseModel):
    summary: str
    entities: List[Entity]
    facts: List[Fact]
    relationships: List[Relationship]
    sentiment: float = Field(..., ge=0.0, le=1.0)
    intent: str = Field(..., description="Intent of the extraction (sharing_info, correction, etc.)")
    importance: int = Field(..., ge=1, le=10)

class ChatNEP(BaseModel):
    segment_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    decay_rate: float
    last_accessed: datetime = Field(default_factory=datetime.now)
    payload: ExtractionPayload
    deprecated: bool = False

class SessionContext(BaseModel):
    """
    Stores conversation history for a specific session.
    This is separate from ChatNEP memories which persist globally.
    """
    session_id: str
    created_at: datetime = Field(default_factory=datetime.now)
    last_active: datetime = Field(default_factory=datetime.now)
    messages: List[Dict[str, str]] = Field(default_factory=list)  # role, content pairs
