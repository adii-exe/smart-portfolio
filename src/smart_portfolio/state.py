from typing import TypedDict
from langchain_core.documents import Document


class PortfolioState(TypedDict, total=False):
    question: str
    rewritten_question: str
    needs_rewrite: bool
    documents: list[Document]
    answer: str
    sources: list[dict]