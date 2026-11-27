
import logging
from uuid import uuid4

from langchain_core.documents import Document

from src.smart_portfolio.services.document_loader import extract_text
from src.smart_portfolio.utility import initialize_text_splitter

logger = logging.getLogger(__name__)


def ingest_document(
    file_bytes: bytes,
    filename: str,
    source_id: str,
    vector_store,
    index,
    ingestion_graph,
):

    # 1. Extract document text using your existing loader.
    text = extract_text(file_bytes, filename)

    if not text.strip():
        raise ValueError("No readable text found in file")

    # 2. Split extracted text using your existing splitter.
    splitter = initialize_text_splitter()
    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("No chunks generated from document")

    # 3. Generate a new version ID.
    version_id = str(uuid4())

    # 4. Prepare LangChain documents.
    documents = []

    for chunk_number, chunk in enumerate(chunks):
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source_id": source_id,
                    "source_filename": filename,
                    "version_id": version_id,
                    "chunk_index": chunk_number,
                },
            )
        )

    # 5. Generate unique IDs for each chunk.
    vector_ids = [
        f"{version_id}-{i}"
        for i in range(len(documents))
    ]

    # 6. Insert the new vector version first.
    try:
        vector_store.add_documents(
            documents=documents,
            ids=vector_ids,
        )

    except Exception:

        logger.exception(
            "[INGESTION] Pinecone insertion failed | Source: %s",
            source_id,
        )

        # Clean up partially inserted vectors.
        index.delete(
            namespace="portfolio",
            filter={
                "$and": [
                    {"source_id": {"$eq": source_id}},
                    {"version_id": {"$eq": version_id}},
                ]
            },
        )

        raise

    # 7. Invoke the Neo4j ingestion graph.
    try:

        graph_result = ingestion_graph.invoke({
            "text": text,
            "filename": filename,
            "source_id": source_id,
            "version_id": version_id,
        })

        if not graph_result.get("graph_stored"):
            raise RuntimeError(
                "Neo4j ingestion graph did not confirm graph storage"
            )

    except Exception:

        logger.exception(
            "[INGESTION] Neo4j graph ingestion failed | Source: %s",
            source_id,
        )

        # Remove only the newly inserted vectors.
        # Previous Pinecone versions remain untouched.
        index.delete(
            namespace="portfolio",
            filter={
                "$and": [
                    {"source_id": {"$eq": source_id}},
                    {"version_id": {"$eq": version_id}},
                ]
            },
        )

        raise

    # 8. Delete previous Pinecone versions only after
    #    both Pinecone insertion and Neo4j ingestion succeed.
    cleanup_warning = None

    try:

        index.delete(
            namespace="portfolio",
            filter={
                "$and": [
                    {"source_id": {"$eq": source_id}},
                    {"version_id": {"$ne": version_id}},
                ]
            },
        )

    except Exception as error:

        # The new version is already successfully stored
        # in both databases. Do not delete it.
        cleanup_warning = (
            "New version was ingested successfully, "
            "but previous Pinecone versions could not be cleaned up."
        )

        logger.exception(
            "[INGESTION] Previous Pinecone version cleanup failed: %s",
            error,
        )

    logger.info(
        "[INGESTION] Completed | Source: %s | Version: %s | Chunks: %s",
        source_id,
        version_id,
        len(documents),
    )

    return {
        "message": "Document ingested successfully",
        "source_id": source_id,
        "filename": filename,
        "chunks_created": len(documents),
        "version_id": version_id,
        "graph_stored": True,
        "cleanup_warning": cleanup_warning,
    }
