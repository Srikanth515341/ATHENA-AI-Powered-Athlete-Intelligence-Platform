"""
RAG Pipeline for ATHENA.

Retrieval Augmented Generation pipeline used for:

- Coach Assistant
- Athlete Report Search
- Injury Risk Explanations
- Recommendations
- Causal Analysis Interpretation

Components
----------
- Embeddings
- FAISS Vector Store
- LangChain Chains
- LLM Layer
"""

from typing import List

try:
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover - compatibility fallback
    from langchain.schema import Document

from src.llm.vector_store import (
    AthenaVectorStore
)
from src.llm.chains import (
    ATHENAChains
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


class RAGPipeline:
    """
    ATHENA Retrieval-Augmented Generation Pipeline.
    """

    def __init__(
        self,
        llm
    ):
        self.llm = llm

        self.vector_store = (
            AthenaVectorStore()
        )

        self.chain = (
            ATHENAChains
            .coach_assistant_chain(
                llm
            )
        )

    def build_knowledge_base(
        self,
        texts: List[str]
    ) -> None:
        """
        Build vector database from text.

        Parameters
        ----------
        texts : List[str]
        """

        self.vector_store.build_from_texts(
            texts
        )

        self.vector_store.save()

        LOGGER.info(
            "Knowledge base created"
        )

    def build_document_store(
        self,
        documents: List[Document]
    ) -> None:
        """
        Build vector database from documents.

        Parameters
        ----------
        documents : List[Document]
        """

        self.vector_store.build_from_documents(
            documents
        )

        self.vector_store.save()

        LOGGER.info(
            "Document store created"
        )

    def load_knowledge_base(
        self
    ) -> None:
        """
        Load saved vector store.
        """

        self.vector_store.load()

        LOGGER.info(
            "Knowledge base loaded"
        )

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5
    ) -> str:
        """
        Retrieve relevant context.

        Parameters
        ----------
        query : str

        top_k : int

        Returns
        -------
        str
        """

        documents = (
            self.vector_store
            .similarity_search(
                query=query,
                top_k=top_k
            )
        )

        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        return context

    def answer_question(
        self,
        question: str,
        top_k: int = 5
    ) -> str:
        """
        Generate answer using retrieved context.

        Parameters
        ----------
        question : str

        top_k : int

        Returns
        -------
        str
        """

        context = (
            self.retrieve_context(
                question,
                top_k
            )
        )

        response = self.chain.run(
            context=context,
            question=question
        )

        LOGGER.info(
            "RAG response generated"
        )

        return response

    def athlete_query(
        self,
        athlete_name: str,
        question: str
    ) -> str:
        """
        Athlete-specific query interface.

        Parameters
        ----------
        athlete_name : str

        question : str

        Returns
        -------
        str
        """

        enhanced_question = (
            f"Athlete: {athlete_name}. "
            f"Question: {question}"
        )

        return self.answer_question(
            enhanced_question
        )

    def knowledge_base_stats(
        self
    ) -> dict:
        """
        Return vector store statistics.

        Returns
        -------
        dict
        """

        return {
            "initialized":
                self.vector_store
                .is_initialized(),
            "documents":
                self.vector_store
                .document_count()
        }