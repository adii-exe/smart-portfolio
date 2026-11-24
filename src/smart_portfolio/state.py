from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langchain_core.documents import Document
from langgraph.graph.message import add_messages


class PortfolioState(TypedDict, total=False):
    question: str
    rewritten_question: str
    needs_rewrite: bool

    messages: Annotated[list[AnyMessage], add_messages]
    resolved_subject: str
    
    documents: list[Document]
    answer: str
    sources: list[dict]