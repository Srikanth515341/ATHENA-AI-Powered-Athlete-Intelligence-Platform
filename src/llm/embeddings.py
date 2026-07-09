"""
Embeddings Module for ATHENA.

This module manages text embeddings used by:

- RAG Pipeline
- Knowledge Retrieval
- Coach Assistant
- Athlete Report Search

Embedding Provider:
- HuggingFace Sentence Transformers

Used by:
- Vector Store
- Retrieval Agent
- LangChain Pipelines
"""

import hashlib
import re
from typing import List

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - optional dependency fallback
    HuggingFaceEmbeddings = None

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class _FallbackEmbeddings:
    """Simple deterministic embedding fallback used when optional packages are unavailable."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def _embed_text(self, text: str) -> List[float]:
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return [0.0] * 32

        vector = [0.0] * 32
        for index, token in enumerate(tokens):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            value = int.from_bytes(digest[:4], "big") / 2**32
            vector[index % 32] += value

        return [value / max(len(tokens), 1) for value in vector]

    def embed_query(self, query: str) -> List[float]:
        return self._embed_text(query)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return [self._embed_text(document) for document in documents]


class ATHENAEmbeddings:
    """
    Embedding service for ATHENA.
    """

    DEFAULT_MODEL = (
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL
    ):
        self.model_name = model_name

        if HuggingFaceEmbeddings is None:
            self.embeddings = _FallbackEmbeddings(model_name=model_name)
        else:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name
            )

        LOGGER.info(
            "Embedding model loaded: %s",
            model_name
        )

    def embed_query(
        self,
        query: str
    ) -> List[float]:
        """
        Generate embedding for query text.

        Parameters
        ----------
        query : str

        Returns
        -------
        List[float]
        """

        return self.embeddings.embed_query(
            query
        )

    def embed_documents(
        self,
        documents: List[str]
    ) -> List[List[float]]:
        """
        Generate embeddings for documents.

        Parameters
        ----------
        documents : List[str]

        Returns
        -------
        List[List[float]]
        """

        return (
            self.embeddings
            .embed_documents(
                documents
            )
        )

    def embedding_dimension(
        self
    ) -> int:
        """
        Return embedding dimension.

        Returns
        -------
        int
        """

        sample = self.embed_query(
            "ATHENA test"
        )

        return len(sample)

    def get_embedding_model(self):
        """
        Return underlying embedding model.

        Returns
        -------
        HuggingFaceEmbeddings
        """

        return self.embeddings

    def model_information(
        self
    ) -> dict:
        """
        Retrieve model metadata.

        Returns
        -------
        dict
        """

        return {
            "model_name":
                self.model_name,
            "embedding_dimension":
                self.embedding_dimension()
        }