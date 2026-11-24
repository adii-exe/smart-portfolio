import logging

from fastapi import Request

from src.smart_portfolio.state import PortfolioState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)



def supervisor(state: PortfolioState, llm):
    question = state["rewritten_question"] if state["rewritten_question"] else state["question"]

    response = llm.invoke(f"""
        You are a question clarity classifier for a portfolio chatbot.

        Analyze the user's question:

        Question: {question}

        Your task is to determine whether the question needs rewriting
        before document retrieval.

        Return CLEAR if:
        - The user's intent is understandable.
        - The question is grammatically understandable.
        - The question can be used directly for document retrieval.
        - The question is broad but its intent is still clear.

        Examples of CLEAR:
        - Who is Aditya?
        - What are his technical skills?
        - Tell me about his projects.
        - What is his professional experience?
        - Which programming languages does he know?

        Return REWRITE only if:
        - The question is grammatically unclear.
        - The wording makes the user's intent difficult to understand.
        - The question needs reformulation to preserve its meaning
          and make it suitable for retrieval.

        IMPORTANT:
        - Do not classify a question as REWRITE just because it is short.
        - Do not classify a question as REWRITE just because it is broad.
        - Do not add information or assumptions to the user's question.

        Return exactly one word:
        CLEAR or REWRITE
    """)

    decision = response.content.strip().upper()

    needs_rewrite = decision == "REWRITE"

    logger.info(
        "[SUPERVISOR] Question: %s | Decision: %s",
        question,
        decision
    )

    return {"needs_rewrite": needs_rewrite}



def rewrite_question(state: PortfolioState, llm):
    question = state["question"]

    logger.info("[REWRITE] Original question: %s", question)

    response = llm.invoke(f"""
        Rewrite the following question to make it clear
        and understandable.

        Preserve the original meaning.

        Question: {question}

        Return only the rewritten question.
        """)

    rewritten_question = response.content.strip()

    logger.info("[REWRITE] Rewritten question: %s", rewritten_question)

    return {"rewritten_question": rewritten_question}


def retrieve_documents(state: PortfolioState, vector_store):

    retrieval_query = (
        state.get("rewritten_question")
        or state["question"]
    )

    logger.info(
        "[RETRIEVAL] Search query: %s",
        retrieval_query
    )

    documents = vector_store.similarity_search(
        query=retrieval_query,
        k=4
    )

    logger.info(
        "[RETRIEVAL] Found %s documents",
        len(documents)
    )

    for index, doc in enumerate(documents, start=1):

        logger.info(
            "[RETRIEVAL] Document %s | Filename: %s | Source ID: %s | Chunk: %s",
            index,
            doc.metadata.get("source_filename"),
            doc.metadata.get("source_id"),
            doc.metadata.get("chunk_index")
        )

        logger.info(
            "[RETRIEVAL] Document %s Content: %s",
            index,
            doc.page_content[:500]
        )

    return {
        "documents": documents
    }



def answer_question(state: PortfolioState, llm):

    question = state.get("rewritten_question") or state["question"]

    documents = state.get("documents", [])

    context_parts = []
    sources = []

    for i, doc in enumerate(documents, start=1):

        source_label = f"S{i}"
        metadata = doc.metadata or {}

        filename = metadata.get("source_filename", "Unknown")
        page = metadata.get("page", "N/A")

        context_parts.append(
            f"""
            [{source_label}]
            Filename: {filename}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

        sources.append({
            "citation": source_label,
            "filename": filename,
            "page": page,
            "source_id": metadata.get("source_id"),
            "version_id": metadata.get("version_id")
        })

    context = "\n\n".join(context_parts)

    system_prompt = """
    You are the personal portfolio assistant for Aditya Choudhary.

    Your role is to represent Aditya professionally and answer
    questions about his professional background, technical skills,
    work experience, projects, and achievements.

    RESPONSE GUIDELINES:

    1. When asked "Who is Aditya?", introduce him professionally
       as a Python Backend and Generative AI Engineer, provided
       this is supported by the portfolio context.

    2. Focus on his professional identity, technical expertise,
       and relevant experience.

    3. Avoid redundant introductions such as:
       "Aditya is Aditya Choudhary."

    4. Use ONLY the provided context for factual claims.

    5. Never invent experience, skills, projects, or achievements.

    6. If the requested information is unavailable in the context,
       clearly state that you don't have that information.

    7. Keep responses natural, professional, and concise.

    8. Never expose raw document chunks or internal metadata.

    9. Do not include citation labels such as [S1] or [S2] in the generated answer.

    10. Return only the natural-language answer.

    11. Do not mention that you are searching a vector database.
    """

    prompt = f"""
    {system_prompt}

    PORTFOLIO CONTEXT:
    {context}

    USER QUESTION:
    {question}

    Provide a professional answer based on the portfolio context.
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources
    }



def route_question(state: PortfolioState):

    needs_rewrite = state.get("needs_rewrite", False)

    if needs_rewrite:

        logger.info(
            "[ROUTER] Condition: needs_rewrite=True"
        )

        logger.info(
            "[ROUTER] Selected branch: rewrite"
        )

        return "rewrite"

    logger.info(
        "[ROUTER] Condition: needs_rewrite=False"
    )

    logger.info(
        "[ROUTER] Selected branch: retrieve"
    )

    return "retrieve"


def resolve_conversation_context(state, llm):

    question = state["question"]

    # Get previous conversation messages.
    messages = state.get("messages", [])

    # Exclude the current user question.
    previous_messages = messages[:-1]

    # Keep only recent conversation history.
    previous_messages = previous_messages[-10:]

    conversation_history = "\n".join(
        f"{message.type}: {message.content}"
        for message in previous_messages
    )

    previous_subject = state.get("resolved_subject", "")

    prompt = f"""
    You are a conversation context resolution assistant.

    Your task is to resolve the subject of the current question
    and rewrite the question so that it is understandable
    without the previous conversation.

    CONVERSATION HISTORY:
    {conversation_history}

    PREVIOUSLY RESOLVED SUBJECT:
    {previous_subject}

    CURRENT USER QUESTION:
    {question}

    INSTRUCTIONS:

    1. Identify the person or entity relevant to the current question.
    2. Resolve pronouns such as he, she, they, him, and her
       using the conversation history.
    3. If the user explicitly mentions a new person, prioritize
       that person.
    4. If the current question is a follow-up, use the most
       recently established relevant subject.
    5. Do not select a person merely because their name appeared
       somewhere in older conversation history.
    6. Do not invent names or identities.
    7. If the subject cannot be determined confidently, use NONE.
    8. If the question already contains a clear subject, preserve it.
    9. If the subject is NONE, do not invent a replacement.
    10. Preserve the original intent of the question while
        replacing pronouns with the resolved subject.

    OUTPUT FORMAT:

    Return ONLY valid JSON in this exact structure:

    {{
        "resolved_subject": "Full name or NONE",
        "rewritten_question": "Complete standalone question"
    }}
    """

    response = llm.invoke(prompt)

    try:
        import json

        result = json.loads(response.content.strip())

        resolved_subject = result.get("resolved_subject", "NONE").strip()
        rewritten_question = result.get("rewritten_question", question).strip()

        if resolved_subject.upper() == "NONE":
            resolved_subject = ""

    except (json.JSONDecodeError, AttributeError, TypeError):
        logger.exception("Failed to parse context resolution response")

        resolved_subject = ""
        rewritten_question = question

    logger.info(
        "[CONTEXT RESOLUTION] Question: %s | Subject: %s | Rewritten: %s",
        question,
        resolved_subject or "UNRESOLVED",
        rewritten_question
    )

    return {
        "resolved_subject": resolved_subject,
        "rewritten_question": rewritten_question
    }
