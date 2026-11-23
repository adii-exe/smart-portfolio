import logging

from httpcore import request
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


def sync_portfolio_document(vector_store, index, source_id: str, content: str):
    try:

        splitter = initialize_text_splitter()

        chunks = splitter.split_text(content)

        documents = [
            Document(
                page_content=chunk, metadata={"source_id": source_id, "chunk_index": i}
            )
            for i, chunk in enumerate(chunks)
        ]

        # Delete previous chunks belonging to this document
        index.delete(namespace="portfolio", filter={"source_id": {"$eq": source_id}})

        # Insert the latest chunks
        ids = [f"{source_id}-{i}" for i in range(len(documents))]

        if documents:
            vector_store.add_documents(documents=documents, ids=ids)

        return {"message": "Portfolio data synchronized", "chunks": len(documents)}

    except Exception as e:
        raise RuntimeError(
            f"Failed to synchronize portfolio document: {type(e).__name__}: {e}"
        )


def retrieve_documents(state, vector_store):

    question = state.get("rewritten_question") or state["question"]

    documents = vector_store.similarity_search(query=question, k=4)

    return {"documents": [doc.page_content for doc in documents]}


def initialize_text_splitter():
    try:

        return RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
        )

    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize text splitter: {type(e).__name__}: {e}"
        )


def check_grok_connectivity(results, llm):
    try:
        message = llm.invoke("Reply with only the word OK.")
        logger.info("LLM connectivity check passed with message: %s", message)
        results["llm"] = {"health": "healthy", "error": None}

        return message

    except Exception as e:
        logger.error("LLM connectivity check failed: %s", str(e))
        results["llm"] = {"health": "unhealthy", "error": str(e)}

def check_pinecone_connectivity(results, index):
    try:
        index.describe_index_stats()
        logger.info("Pinecone connectivity check passed.")
        results["pinecone"] = {"health": "healthy", "error": None}

    except Exception as e:
        logger.error("Pinecone connectivity check failed: %s", str(e))
        results["pinecone"] = {"health": "unhealthy", "error": str(e)}