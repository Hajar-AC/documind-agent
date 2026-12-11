import hashlib
import math
from typing import List

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import settings


class DeterministicFallbackEmbeddings(Embeddings):
    """Embeddings déterministes de secours (768d) si aucun serveur Ollama/OpenAI n'est joignable."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _encode(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            for i in range(0, len(digest), 2):
                idx = ((digest[i] << 8) + digest[i + 1]) % self.dim
                sign = 1.0 if (digest[i] % 2 == 0) else -1.0
                vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)


def get_chat_llm(temperature: float = 0.1) -> BaseChatModel:
    """Retourne le modèle de langage configuré (Ollama local ou API compatible OpenAI)."""
    if settings.LLM_PROVIDER == "openai_compatible" and settings.OPENAI_API_KEY:
        return ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_API_BASE,
            temperature=temperature,
        )
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=temperature,
    )


def get_embeddings_model() -> Embeddings:
    """Retourne le modèle d'embeddings configuré."""
    if settings.LLM_PROVIDER == "openai_compatible" and settings.OPENAI_API_KEY:
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_API_BASE,
        )
    return OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
    )
