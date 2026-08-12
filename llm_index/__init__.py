"""llm-index: LLMIndexing + Ollama warming + caches + model-aware RAG."""

from llm_index.cache import AnswerCache, CacheHub, EmbeddingCache, SearchCache
from llm_index.index import LLMIndex, LLMIndexing, SearchHit
from llm_index.indexer import DocumentIndexer
from llm_index.ollama import OllamaClient, OllamaWarmer
from llm_index.profiles import ModelProfile, get_profile, list_profiles
from llm_index.rag import RAGEngine, extractive_answer

__all__ = [
    "AnswerCache",
    "CacheHub",
    "DocumentIndexer",
    "EmbeddingCache",
    "LLMIndex",
    "LLMIndexing",
    "ModelProfile",
    "OllamaClient",
    "OllamaWarmer",
    "RAGEngine",
    "SearchCache",
    "SearchHit",
    "extractive_answer",
    "get_profile",
    "list_profiles",
]

__version__ = "0.3.1"
