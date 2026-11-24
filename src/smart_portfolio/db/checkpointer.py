import os
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv

load_dotenv()


def create_checkpointer():
    return PostgresSaver.from_conn_string(
        os.getenv("POSTGRES_URI")
    )