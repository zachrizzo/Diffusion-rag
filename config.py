import os
from typing import Literal, Optional, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from ollama_embeddings import OllamaEmbedder
from ollama_extractor import OllamaExtractor

# Load environment variables
load_dotenv()

# Engine types
EngineType = Literal["openai", "anthropic", "ollama"]

class Config:
    """Global configuration for Defusion RAG."""
    
    def __init__(self):
        self.engine: EngineType = os.getenv("RAG_ENGINE", "openai").lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        
        # Model defaults
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:32b")
        self.ollama_embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.openai_embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

        print(f"[Config] Active Engine: {self.engine.upper()}")

    def get_llm(self, temperature: float = 0) -> Any:
        """Get the configured Chat LLM."""
        if self.engine == "openai":
            return ChatOpenAI(
                model=self.openai_model,
                temperature=temperature,
                api_key=self.openai_api_key
            )
        elif self.engine == "anthropic":
            if not self.anthropic_api_key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment")
            return ChatAnthropic(
                model=self.anthropic_model,
                temperature=temperature,
                api_key=self.anthropic_api_key
            )
        elif self.engine == "ollama":
            # For Ollama, we typically use the custom extractor/embedder directly
            # but for Chat, we might want a LangChain wrapper.
            # Let's use ChatOllama from langchain_community if needed, 
            # but for now we might not have it installed.
            # Let's assume we use ChatOpenAI compatible endpoint or similar.
            # Actually, for the chat graph, we need a LangChain ChatModel.
            from langchain_community.chat_models import ChatOllama
            return ChatOllama(
                model=self.ollama_model,
                temperature=temperature
            )
        else:
            raise ValueError(f"Unknown engine: {self.engine}")

    def get_embedder(self) -> Any:
        """
        Get the configured Embedder.
        ALWAYS uses Ollama embeddings for consistency and cost savings.
        This ensures 768-dim embeddings regardless of chat model.
        """
        return OllamaEmbedder(model=self.ollama_embedding_model)

    def get_extractor(self) -> Any:
        """Get the configured Extractor (for ingestion)."""
        if self.engine == "ollama":
            return OllamaExtractor(model=self.ollama_model)
        else:
            # For OpenAI/Anthropic, we use the LLM with structured output
            # The ingest.py logic handles this by default if no custom extractor is passed.
            # So we return None to signal "use default structured output logic"
            # UNLESS we want to force a specific extractor class.
            return None

# Global instance
config = Config()
