import logging
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pinecone import Pinecone

from smart_portfolio.graphs.graph import create_graph
from vector_store.pinecone import initialize_embeddings, initialize_vector_store

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def initialize_dependencies(checkpointer):

    from smart_portfolio.db.neo4j import neo4j_connection
    from smart_portfolio.graphs.ingestion_graph import create_ingestion_graph

    try:
        groq_api_key = os.getenv("GROQ_API_KEY")
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        index_name = os.getenv("PINECONE_INDEX_NAME")

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing")

        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is missing")

        if not index_name:
            raise ValueError("PINECONE_INDEX_NAME is missing")

        # Initialize Groq LLM
        llm = init_chat_model(
            "openai/gpt-oss-120b",
            model_provider="groq",
            api_key=groq_api_key,
            temperature=0,
            timeout=30,
        )

        # Initialize Pinecone
        pinecone = Pinecone(api_key=pinecone_api_key)

        index = pinecone.Index(index_name)

        # Initialize embeddings
        embeddings = initialize_embeddings()

        # Initialize vector store
        vector_store = initialize_vector_store(index, embeddings)

        neo4j_connection.driver.verify_connectivity()

        graph = create_graph(
            llm=llm,
            vector_store=vector_store,
            neo4j_connection=neo4j_connection,
            checkpointer=checkpointer,
        )

        # Compile ingestion graph using existing LLM and Neo4j connection
        ingestion_graph = create_ingestion_graph(
            llm=llm,
            neo4j_connection=neo4j_connection,
        )

        return {
            "llm": llm,
            "pinecone": pinecone,
            "index": index,
            "embeddings": embeddings,
            "vector_store": vector_store,
            "neo4j_connection": neo4j_connection,
            "graph": graph,
            "ingestion_graph": ingestion_graph,
        }

    except Exception as e:
        logger.error(f"Dependency initialization failed: {type(e).__name__}: {e}")
        raise
