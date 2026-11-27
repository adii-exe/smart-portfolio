
from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langchain_core.documents import Document
from langgraph.graph.message import add_messages


class PortfolioState(TypedDict, total=False):
    # Incoming question
    question: str
    rewritten_question: str

    # Conversation context
    messages: Annotated[list[AnyMessage], add_messages]
    resolved_subject: str

    # Canonical Neo4j identity
    neo4j_person_key: str

    # Supervisor decision
    question_type: str
    next_action: str
    neo4j_scope: str
    reasoning: str

    # Workflow tracking
    needs_rewrite: bool
    rewrite_done: bool
    pinecone_retrieved: bool
    neo4j_retrieved: bool
    retrieval_attempts: int

    # Retrieval results
    documents: list[Document]
    neo4j_results: list[dict]

    # Final response
    answer: str
    sources: list[dict]
