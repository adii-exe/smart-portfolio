import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from smart_portfolio.utility import check_grok_connectivity, check_pinecone_connectivity
from src.smart_portfolio.constant import ALLOWED_EXTENSIONS, MAX_FILE_SIZE
from src.smart_portfolio.services.ingestion_service import ingest_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

router = APIRouter()


class QuestionRequest(BaseModel):
    question: str
    conversation_id: str


@router.post("/ask")
def ask_question(payload: QuestionRequest, request: Request):

    try:
        # Get the compiled graph
        graph = request.app.state.graph

        config = {
            "configurable": {
                "thread_id": payload.conversation_id
            }
        }

        initial_state = {
            "question": payload.question,
            "messages": [
                HumanMessage(content=payload.question)
            ],
            "rewritten_question": ""
        }

        result = graph.invoke(
            initial_state,
            config=config
        )

        return {
            "conversation_id": payload.conversation_id,
            "question": payload.question,
            "answer": result.get("answer"),
            "sources": result.get("sources", [])
        }

    except Exception:
        logger.exception("Error while processing question")

        raise HTTPException(status_code=500, detail="Failed to process your question")


@router.get("/health")
def health(request: Request):

    results = {
        "application": {"health": "healthy", "error": None},
        "llm": {"health": "unknown", "error": None},
        "pinecone": {"health": "unknown", "error": None},
    }

    # Check Grok connectivity
    check_grok_connectivity(results, request.app.state.llm)

    # Check Pinecone connectivity
    check_pinecone_connectivity(results, request.app.state.index)

    all_healthy = all(service["health"] == "healthy" for service in results.values())
    logger.info(
        "Health check completed. Overall status: %s",
        "healthy" if all_healthy else "degraded",
    )

    return JSONResponse(
        status_code=200 if all_healthy else 503,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "services": results,
        },
    )


@router.post("/upload")
def upload_document(
    request: Request, source_id: str = Form(...), file: UploadFile = File(...)
):
    filename = file.filename or ""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if f".{extension}" not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    file_bytes = file.file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File size exceeds the 10 MB limit")

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        result = ingest_document(
            file_bytes=file_bytes,
            filename=filename,
            source_id=source_id,
            vector_store=request.app.state.vector_store,
            index=request.app.state.index,
            ingestion_graph=request.app.state.ingestion_graph,
        )

        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        logger.error("Unexpected error occurred: %s", str(error))
        raise HTTPException(status_code=500, detail="Document ingestion failed")
