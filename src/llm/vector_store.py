"""
Vector Store Module for ATHENA.

This module manages vector storage and retrieval for:

- Athlete Reports
- Explainability Reports
- Causal Analysis Reports
- Recommendations
- Coach Assistant Knowledge Base

Backend:
- FAISS

Used by:
- RAG Pipeline
- Coach Assistant
- Retrieval System
"""

from pathlib import Path
from typing import List

try:
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover - compatibility fallback
    from langchain.schema import Document

try:
    from langchain_community.vectorstores import FAISS
except ImportError:  # pragma: no cover - compatibility fallback
    from langchain.vectorstores import FAISS

from src.llm.embeddings import ATHENAEmbeddings
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class AthenaVectorStore:
    """
    FAISS vector store manager.
    """

    VECTORSTORE_DIRECTORY = Path(
        "models_artifacts/vector_store"
    )

    def __init__(self):
        self.embedding_service = (
            ATHENAEmbeddings()
        )

        self.vectorstore = None

    def build_from_texts(
        self,
        texts: List[str]
    ) -> None:
        """
        Create vector store from text list.

        Parameters
        ----------
        texts : List[str]
        """

        self.vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=(
                self.embedding_service
                .get_embedding_model()
            )
        )

        LOGGER.info(
            "Vector store created with %s documents",
            len(texts)
        )

    def build_from_documents(
        self,
        documents: List[Document]
    ) -> None:
        """
        Create vector store from documents.

        Parameters
        ----------
        documents : List[Document]
        """

        self.vectorstore = (
            FAISS.from_documents(
                documents=documents,
                embedding=(
                    self.embedding_service
                    .get_embedding_model()
                )
            )
        )

        LOGGER.info(
            "Vector store created from documents"
        )

    def similarity_search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Document]:
        """
        Perform similarity search.

        Parameters
        ----------
        query : str

        top_k : int

        Returns
        -------
        List[Document]
        """

        if self.vectorstore is None:
            raise ValueError(
                "Vector store has not been initialized."
            )

        return self.vectorstore.similarity_search(
            query=query,
            k=top_k
        )

    def save(
        self
    ) -> str:
        """
        Persist vector store.

        Returns
        -------
        str
        """

        if self.vectorstore is None:
            raise ValueError(
                "Vector store has not been initialized."
            )

        self.VECTORSTORE_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vectorstore.save_local(
            str(
                self.VECTORSTORE_DIRECTORY
            )
        )

        LOGGER.info(
            "Vector store saved to %s",
            self.VECTORSTORE_DIRECTORY
        )

        return str(
            self.VECTORSTORE_DIRECTORY
        )

    def load(
        self
    ) -> None:
        """
        Load persisted vector store.
        """

        self.vectorstore = FAISS.load_local(
            folder_path=str(
                self.VECTORSTORE_DIRECTORY
            ),
            embeddings=(
                self.embedding_service
                .get_embedding_model()
            ),
            allow_dangerous_deserialization=True
        )

        LOGGER.info(
            "Vector store loaded successfully"
        )

    def document_count(
        self
    ) -> int:
        """
        Return indexed document count.

        Returns
        -------
        int
        """

        if self.vectorstore is None:
            return 0

        return self.vectorstore.index.ntotal

    def is_initialized(
        self
    ) -> bool:
        """
        Check vector store status.

        Returns
        -------
        bool
        """

        return self.vectorstore is not None