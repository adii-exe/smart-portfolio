import logging

from fastapi import Request
from langgraph.graph import END, START, StateGraph

from smart_portfolio.db import checkpointer
from smart_portfolio.tracing import trace_node
from src.smart_portfolio.graph_utility import (
    answer_question,
    retrieve_documents,
    rewrite_question,
    supervisor,
    route_question,
    resolve_conversation_context
)
from src.smart_portfolio.state import PortfolioState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_graph(llm, vector_store, checkpointer):

    try:

        graph = StateGraph(PortfolioState)

        # Register nodes
        graph.add_node(
            "supervisor",
            trace_node(
                "supervisor",
                lambda state: supervisor(state, llm)
            )
        )

        graph.add_node(
            "conversation_context_resolver",
            trace_node(
                "conversation_context_resolver",
                lambda state: resolve_conversation_context(state, llm)
            )
        )


        graph.add_node(
            "rewrite",
            trace_node(
                "rewrite",
                lambda state: rewrite_question(state, llm)
            )
        )

        graph.add_node(
            "retrieve",
            trace_node(
                "retrieve",
                lambda state: retrieve_documents(state, vector_store)
            )
        )

        graph.add_node(
            "answer",
            trace_node(
                "answer",
                lambda state: answer_question(state, llm)
            )
        )

        # Starting point
        graph.add_edge(START, "conversation_context_resolver")

        graph.add_edge("conversation_context_resolver", "supervisor")

        graph.add_conditional_edges(
            "supervisor", route_question, {"rewrite": "rewrite", "retrieve": "retrieve"}
        )

        # Continue workflow
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", END)

        compiled_graph = graph.compile(checkpointer=checkpointer)

        logger.info(
            "[GRAPH] Portfolio graph compiled successfully"
        )

        return compiled_graph

    except Exception as e:
        logger.error(f"Graph creation failed: {type(e).__name__}: {e}")
        raise
