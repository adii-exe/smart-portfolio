from uuid import uuid4

from langchain_core.documents import Document
from sympy import re

from src.smart_portfolio.services.document_loader import extract_text
from src.smart_portfolio.utility import initialize_text_splitter


def ingest_document(
    file_bytes: bytes, filename: str, source_id: str, vector_store, index
):
    # 1. Extract document text
    text = extract_text(file_bytes, filename)

    if not text.strip():
        raise ValueError("No readable text found in file")

    # 2. Split extracted text
    splitter = initialize_text_splitter()
    chunks = splitter.split_text(text)

    # 3. Generate a new version ID
    version_id = str(uuid4())

    # 4. Prepare LangChain documents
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

    # 5. Generate unique IDs for each chunk
    vector_ids = [f"{version_id}-{i}" for i in range(len(documents))]

    # 6. Insert the new version first
    try:
        vector_store.add_documents(documents=documents, ids=vector_ids)

    except Exception:
        # Clean up any partially inserted new vectors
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

    # 7. Delete previous versions of this document
    index.delete(
        namespace="portfolio",
        filter={
            "$and": [
                {"source_id": {"$eq": source_id}},
                {"version_id": {"$ne": version_id}},
            ]
        },
    )

    return {
        "message": "Document ingested successfully",
        "source_id": source_id,
        "filename": filename,
        "chunks_created": len(documents),
        "version_id": version_id,
    }
