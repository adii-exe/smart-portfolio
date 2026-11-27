
import logging

from langgraph.graph import END, START, StateGraph

from smart_portfolio.tracing import trace_node

from smart_portfolio.graphs.graph_utility import (
    answer_question,
    retrieve_documents,
    retrieve_from_neo4j,
    rewrite_question,
    supervisor,
    route_question,
    resolve_conversation_context,
)

from smart_portfolio.state import PortfolioState


logger = logging.getLogger(__name__)


def create_graph(
    llm,
    vector_store,
    neo4j_connection,
    checkpointer,
):

    try:

        graph = StateGraph(PortfolioState)

        # --------------------------------------------------
        # Register nodes
        # --------------------------------------------------

        graph.add_node(
            "conversation_context_resolver",
            trace_node(
                "conversation_context_resolver",
                lambda state: resolve_conversation_context(
                    state,
                    llm,
                    neo4j_connection,
                ),
            ),
        )

        graph.add_node(
            "supervisor",
            trace_node(
                "supervisor",
                lambda state: supervisor(state, llm),
            ),
        )

        graph.add_node(
            "rewrite",
            trace_node(
                "rewrite",
                lambda state: rewrite_question(state, llm),
            ),
        )

        graph.add_node(
            "pinecone_retrieve",
            trace_node(
                "pinecone_retrieve",
                lambda state: retrieve_documents(
                    state,
                    vector_store,
                ),
            ),
        )

        graph.add_node(
            "neo4j_retrieve",
            trace_node(
                "neo4j_retrieve",
                lambda state: retrieve_from_neo4j(
                    state,
                    neo4j_connection,
                ),
            ),
        )

        graph.add_node(
            "answer",
            trace_node(
                "answer",
                lambda state: answer_question(state, llm),
            ),
        )

        # --------------------------------------------------
        # Graph edges
        # --------------------------------------------------

        graph.add_edge(
            START,
            "conversation_context_resolver",
        )

        graph.add_edge(
            "conversation_context_resolver",
            "supervisor",
        )

        graph.add_conditional_edges(
            "supervisor",
            route_question,
            {
                "rewrite": "rewrite",
                "pinecone": "pinecone_retrieve",
                "neo4j": "neo4j_retrieve",
                "answer": "answer",
            },
        )

        # Every worker returns control to supervisor.
        graph.add_edge("rewrite", "supervisor")

        graph.add_edge(
            "pinecone_retrieve",
            "supervisor",
        )

        graph.add_edge(
            "neo4j_retrieve",
            "supervisor",
        )

        graph.add_edge("answer", END)

        compiled_graph = graph.compile(
            checkpointer=checkpointer,
        )

        logger.info(
            "[GRAPH] Supervisor-controlled portfolio graph compiled."
        )

        return compiled_graph

    except Exception:
        logger.exception(
            "[GRAPH] Graph creation failed."
        )
        raise
