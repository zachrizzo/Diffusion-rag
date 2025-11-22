import os
from typing import List, Dict, Any, TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from dotenv import load_dotenv

from ingest import generate_nep_node
from graph import app as retrieval_graph
from embeddings import embedder
from schema import ChatNEP
from config import config

# Load environment variables
load_dotenv()

# Initialize LLM from global config
llm = config.get_llm()

class ChatState(TypedDict):
    user_input: str
    messages: List[BaseMessage]
    intent: List[str] # ["query", "ingest"] or subset
    retrieved_memories: List[ChatNEP]
    new_memory: ChatNEP | None
    final_response: str

# --- Nodes ---

async def router_node(state: ChatState) -> Dict[str, Any]:
    """
    Classify user intent.
    """
    user_input = state["user_input"]
    
    # Simple router prompt
    # In a real app, use structured output
    prompt = f"""Analyze the user input and determine the intent.
    Return ONLY a comma-separated list of intents from: 'query', 'ingest', 'chat'.
    
    - 'query': User is asking a question or looking for information.
    - 'ingest': User is stating a fact, opinion, or personal detail to be remembered.
    - 'chat': Casual conversation, greeting, or follow-up without specific info needs.
    
    If it's both (e.g. "I moved to NY, where is the best pizza?"), return 'ingest, query'.
    
    User Input: {user_input}
    """
    
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    content = response.content.lower().strip()
    
    intents = [i.strip() for i in content.split(",")]
    
    # Normalize
    valid_intents = []
    if "query" in intents: valid_intents.append("query")
    if "ingest" in intents: valid_intents.append("ingest")
    if not valid_intents: valid_intents.append("chat")
    
    return {"intent": valid_intents}

async def retrieval_node(state: ChatState) -> Dict[str, Any]:
    """
    Call the existing retrieval graph.
    """
    user_input = state["user_input"]
    # Embed
    vec = embedder.embed_query(user_input)
    
    inputs = {
        "query_vector": vec,
        "user_vector": vec,
        "current_hops": 0,
        "retrieved_neps": {},
        "entropy": 0.0,
        "similarities": []
    }
    
    result = await retrieval_graph.ainvoke(inputs)
    retrieved_map = result["retrieved_neps"]
    
    return {"retrieved_memories": list(retrieved_map.values())}

async def ingest_node(state: ChatState) -> Dict[str, Any]:
    """
    Call the existing ingestion logic.
    """
    user_input = state["user_input"]
    
    ingest_state = {
        "user_input": user_input
        # user_embedding will be generated inside generate_nep_node if missing
    }
    
    # Pass configured extractor/embedder to ensure correct engine is used
    # This is crucial for Ollama which needs a custom extractor
    result = await generate_nep_node(
        ingest_state,
        custom_extractor=config.get_extractor(),
        custom_embedder=config.get_embedder()
    )
    
    if "error" in result:
        return {"new_memory": None}
        
    return {"new_memory": result["generated_nep"]}

async def generation_node(state: ChatState) -> Dict[str, Any]:
    """
    Synthesize final response.
    """
    user_input = state["user_input"]
    memories = state.get("retrieved_memories", [])
    new_mem = state.get("new_memory")
    
    context_str = ""
    if memories:
        context_str += "Retrieved Context:\n" + "\n".join([f"- {m.payload.summary}" for m in memories]) + "\n\n"
    
    if new_mem:
        context_str += f"Just Learned: {new_mem.payload.summary}\n\n"
        
    prompt = f"""You are a helpful AI assistant with long-term memory.
    
    {context_str}
    
    User Input: {user_input}
    
    Respond naturally to the user. 
    If you learned something new, acknowledge it briefly.
    If you retrieved information, use it to answer.
    """
    
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    
    return {"final_response": response.content}

# --- Graph ---

workflow = StateGraph(ChatState)

workflow.add_node("router", router_node)
workflow.add_node("retrieve", retrieval_node)
workflow.add_node("ingest", ingest_node)
workflow.add_node("generate", generation_node)

workflow.set_entry_point("router")

def route_logic(state: ChatState) -> str:
    """
    Route based on intent. For mixed intents, prioritize ingest first.
    Sequential flow: ingest -> retrieve -> generate OR retrieve -> generate OR generate
    """
    intents = state["intent"]

    # If both ingest and query, do ingest first (it will flow to retrieve)
    if "ingest" in intents:
        return "ingest"
    elif "query" in intents:
        return "retrieve"
    else:
        # Pure chat, no memory operations needed
        return "generate"

workflow.add_conditional_edges(
    "router",
    route_logic,
    {
        "ingest": "ingest",
        "retrieve": "retrieve",
        "generate": "generate"
    }
)

# Sequential flow edges
workflow.add_edge("ingest", "retrieve")  # After ingest, always retrieve for context
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)  # End after generation

app = workflow.compile()
