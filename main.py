import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.smart_portfolio.dependencies import initialize_dependencies
from src.smart_portfolio.router import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing application dependencies...")

    # Initialize once during application startup
    dependencies = initialize_dependencies()

    # Store clients in application state
    app.state.llm = dependencies["llm"]
    app.state.pinecone = dependencies["pinecone"]
    app.state.index = dependencies["index"]
    app.state.embeddings = dependencies["embeddings"]
    app.state.vector_store = dependencies["vector_store"]
    app.state.graph = dependencies["graph"]

    logger.info("Application dependencies initialized successfully.")

    yield

    # Application shutdown
    logger.info("Application shutting down...")


app = FastAPI(title="Smart Portfolio API", version="1.0.0", lifespan=lifespan)
app.include_router(router, prefix="/api")
