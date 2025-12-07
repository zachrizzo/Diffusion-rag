"""Wrapper around the official Mem0 client for baseline responses."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

try:
    from mem0 import MemoryClient
except ImportError:  # pragma: no cover - handled at runtime
    MemoryClient = None  # type: ignore

from mem_baseline import LocalMem0Store
from nep_memory.config import get_settings


class Mem0Agent:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.api_key = os.getenv("MEM0_API_KEY")
        force_local = os.getenv("MEM0_LOCAL", "").lower() in {"1", "true", "yes"}
        self.client: Optional[MemoryClient] = None
        self.local_store: Optional[LocalMem0Store] = None
        if not force_local and MemoryClient is not None and self.api_key:
            try:
                self.client = MemoryClient(api_key=self.api_key)
            except Exception as exc:  # pragma: no cover - informative fallback
                print(f"[mem0] failed to initialize: {exc}")
                self.client = None
        if force_local or self.client is None:
            self.local_store = LocalMem0Store()
        self.llm = ChatOllama(
            model=self.settings.llm_model,
            base_url=self.settings.ollama_base_url,
            temperature=0.15,  # Match NEP agent temperature for fair comparison
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are the mem0 baseline assistant. Use mem0 memories if available to answer.",
                ),
                MessagesPlaceholder(variable_name="history"),
                (
                    "human",
                    "Question: {message}\nmem0 memories:\n{memories}\nAnswer succinctly.",
                ),
            ]
        )

    def run(self, *, message: str, session_id: str, history: Optional[List[Dict[str, str]]] = None) -> Dict:
        history = history or []
        formatted_history = [
            HumanMessage(content=item["content"]) if item["role"] == "user" else AIMessage(content=item["content"])
            for item in history
        ]
        memories_text = "(mem0 not configured)"
        raw_results: List[Dict] = []
        error: Optional[str] = None
        if self.client:
            try:
                result = self.client.search(query=message, user_id=session_id, top_k=5)
                raw_results = result.get("results", [])
                if raw_results:
                    memories_text = "\n".join(
                        f"- {item.get('memory', '')} (score={item.get('score', 0):.2f})"
                        for item in raw_results
                    )
                else:
                    memories_text = "(no mem0 memories)"
            except Exception as exc:  # pragma: no cover - network
                error = str(exc)
                memories_text = f"(mem0 error: {error})"
        elif self.local_store:
            raw_results = self.local_store.search(session_id=session_id, query=message, top_k=5)
            if raw_results:
                memories_text = "\n".join(
                    f"- {item.get('memory', '')} (score={item.get('score', 0):.2f})"
                    for item in raw_results
                )
            else:
                memories_text = "(no mem0 memories)"
        prompt_value = self.prompt.invoke(
            {"history": formatted_history, "message": message, "memories": memories_text}
        )
        response = self.llm.invoke(prompt_value)
        content = response.content if isinstance(response, AIMessage) else str(response)
        if self.client:
            try:
                self.client.add(
                    messages=[
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": content},
                    ],
                    user_id=session_id,
                )
            except Exception as exc:  # pragma: no cover
                error = (error or "") + f" | mem0 add failed: {exc}"
        elif self.local_store:
            self.local_store.add(session_id=session_id, text=message, response=content)
        return {
            "response": content,
            "memories": raw_results,
            "error": error,
        }

    def reset(self) -> Dict[str, str]:
        if self.client:
            try:
                self.client.reset()
                return {"status": "cleared", "mode": "cloud"}
            except Exception as exc:  # pragma: no cover - remote failures
                return {"status": "error", "reason": str(exc)}
        if self.local_store:
            count = self.local_store.reset()
            return {"status": "cleared", "mode": "local", "count": count}
        return {"status": "skipped", "reason": "mem0 not configured"}
