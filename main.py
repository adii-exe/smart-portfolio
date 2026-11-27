import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from smart_portfolio import dependencies
from src.smart_portfolio.dependencies import initialize_dependencies
from src.smart_portfolio.router import router
from langgraph.checkpoint.postgres import PostgresSaver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing application dependencies...")

    postgres_uri = os.getenv("POSTGRES_URI")

    if not postgres_uri:
        raise ValueError("POSTGRES_URI is missing")

    with PostgresSaver.from_conn_string(postgres_uri) as checkpointer:

        # Create checkpoint tables if they don't exist
        checkpointer.setup()

        # Initialize application dependencies
        dependencies = initialize_dependencies(
            checkpointer=checkpointer
        )

        # Store dependencies in application state
        app.state.llm = dependencies["llm"]
        app.state.pinecone = dependencies["pinecone"]
        app.state.index = dependencies["index"]
        app.state.embeddings = dependencies["embeddings"]
        app.state.vector_store = dependencies["vector_store"]
        app.state.graph = dependencies["graph"]
        app.state.neo4j_connection = dependencies["neo4j_connection"]
        app.state.ingestion_graph = dependencies["ingestion_graph"]

        logger.info(
            "Application dependencies initialized successfully."
        )

        yield
        
        dependencies["neo4j_connection"].close()

    # PostgreSQL connection closes after application shutdown
    logger.info("Application shutting down...")


app = FastAPI(title="Smart Portfolio API", version="1.0.0", lifespan=lifespan)
app.include_router(router, prefix="/api")
