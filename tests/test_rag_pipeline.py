"""
Tests for ATHENA RAG Pipeline.
"""

from unittest.mock import MagicMock

from langchain.schema import Document

from src.llm.rag_pipeline import (
    RAGPipeline
)


def test_pipeline_initialization():
    """
    Test pipeline creation.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    assert pipeline is not None

    assert pipeline.llm == mock_llm


def test_knowledge_base_stats():
    """
    Test knowledge base statistics.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.vector_store = (
        MagicMock()
    )

    pipeline.vector_store.is_initialized.return_value = True

    pipeline.vector_store.document_count.return_value = 10

    stats = (
        pipeline.knowledge_base_stats()
    )

    assert (
        stats["initialized"]
        is True
    )

    assert (
        stats["documents"]
        == 10
    )


def test_retrieve_context():
    """
    Test context retrieval.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    document_1 = Document(
        page_content=
        "Athlete workload is high."
    )

    document_2 = Document(
        page_content=
        "Recovery score is low."
    )

    pipeline.vector_store = (
        MagicMock()
    )

    pipeline.vector_store.similarity_search.return_value = [
        document_1,
        document_2
    ]

    context = (
        pipeline.retrieve_context(
            query="injury risk"
        )
    )

    assert (
        "Athlete workload is high."
        in context
    )

    assert (
        "Recovery score is low."
        in context
    )


def test_answer_question():
    """
    Test RAG question answering.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.retrieve_context = (
        MagicMock(
            return_value=
            "Athlete fatigue is high."
        )
    )

    pipeline.chain = (
        MagicMock()
    )

    pipeline.chain.run.return_value = (
        "High fatigue increases injury risk."
    )

    response = (
        pipeline.answer_question(
            "Why is injury risk high?"
        )
    )

    assert (
        response
        ==
        "High fatigue increases injury risk."
    )


def test_athlete_query():
    """
    Test athlete-specific query.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.answer_question = (
        MagicMock(
            return_value=
            "Athlete explanation"
        )
    )

    result = (
        pipeline.athlete_query(
            athlete_name="John Doe",
            question="Risk summary?"
        )
    )

    assert (
        result
        ==
        "Athlete explanation"
    )


def test_build_knowledge_base():
    """
    Test vector store creation.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.vector_store = (
        MagicMock()
    )

    pipeline.build_knowledge_base(
        [
            "Document 1",
            "Document 2"
        ]
    )

    pipeline.vector_store.build_from_texts.assert_called_once()

    pipeline.vector_store.save.assert_called_once()


def test_build_document_store():
    """
    Test document ingestion.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.vector_store = (
        MagicMock()
    )

    documents = [
        Document(
            page_content=
            "Athlete report"
        )
    ]

    pipeline.build_document_store(
        documents
    )

    pipeline.vector_store.build_from_documents.assert_called_once()

    pipeline.vector_store.save.assert_called_once()


def test_load_knowledge_base():
    """
    Test vector store loading.
    """

    mock_llm = MagicMock()

    pipeline = RAGPipeline(
        llm=mock_llm
    )

    pipeline.vector_store = (
        MagicMock()
    )

    pipeline.load_knowledge_base()

    pipeline.vector_store.load.assert_called_once()