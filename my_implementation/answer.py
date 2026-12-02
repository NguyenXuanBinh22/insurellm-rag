import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv

from my_implementation.guardrails import (
    INPUT_BLOCKED_RESPONSE,
    OUTPUT_BLOCKED_RESPONSE,
    check_input_guardrail,
    check_output_guardrail,
)


load_dotenv(override=True)

MODEL = "gpt-6-luna"
DB_NAME = str(Path(__file__).parent.parent / "vector_db_trial")

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
wait = wait_exponential(multiplier=1, min=10, max=240)
RETRIEVAL_K = 20
FINAL_K = 10
RELEVANCE_SCORE_THRESHOLD = 0.25
NO_CONTEXT_RESPONSE = (
    "I'm sorry, I don't have information about that in Insurellm's Knowledge Base. "
    "I can only answer questions based on Insurellm's internal documents."
)

SMALL_TALK_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^(?:hi|hello|hey|hi there|hello there|good morning|good afternoon|good evening|howdy|greetings)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Hello! I'm the Insurellm assistant. Ask me anything about Insurellm's company overview, products, employees, or contracts.",
    ),
    (
        re.compile(
            r"^(?:chào|xin chào|chào bạn|chào bot|chào trợ lý|alo|hello bạn|hi bạn|chào buổi sáng|chào buổi chiều|chào buổi tối)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Xin chào! Tôi là trợ lý của Insurellm. Bạn có thể hỏi tôi về thông tin công ty, sản phẩm, nhân sự hoặc hợp đồng của Insurellm.",
    ),
    (
        re.compile(
            r"^(?:thanks|thank you|thx|ty|tks|thanks a lot|thank you very much|appreciate it)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "You're welcome! Let me know if you have any other questions about Insurellm.",
    ),
    (
        re.compile(
            r"^(?:cảm ơn|cám ơn|cảm ơn bạn|cám ơn bạn|cảm ơn nhiều|cám ơn nhiều|cảm ơn nhé|thanks bạn)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Không có gì! Nếu bạn cần hỏi thêm thông tin về Insurellm, cứ nhắn cho tôi nhé.",
    ),
    (
        re.compile(
            r"^(?:bye|goodbye|see you|see ya|have a nice day|have a good day)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Goodbye! Feel free to come back anytime if you have questions about Insurellm.",
    ),
    (
        re.compile(
            r"^(?:tạm biệt|chào tạm biệt|hẹn gặp lại|pp|bye bye)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Tạm biệt! Hẹn gặp lại bạn khi cần tra cứu thông tin về Insurellm.",
    ),
    (
        re.compile(
            r"^(?:who are you|what are you|what can you do|how can you help|how can you help me|help)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "I'm the Insurellm Expert Assistant. I can answer questions based on Insurellm's internal Knowledge Base, including company information, products, employees, and contracts.",
    ),
    (
        re.compile(
            r"^(?:bạn là ai|bạn làm được gì|bạn có thể làm gì|bạn giúp được gì|bạn có thể giúp gì|bạn có thể giúp gì cho tôi|giúp tôi với)[!.?,~]*$",
            re.IGNORECASE,
        ),
        "Tôi là trợ lý hỏi đáp của Insurellm. Tôi có thể trả lời các câu hỏi dựa trên Knowledge Base nội bộ của Insurellm về công ty, sản phẩm, nhân sự và hợp đồng.",
    ),
)


def match_small_talk(question: str) -> str | None:
    """Return a friendly reply for pure greetings or small talk, or None for real queries."""
    if not question:
        return None
    normalized = re.sub(r"\s+", " ", question.strip())
    if not normalized:
        return None
    for pattern, reply in SMALL_TALK_RULES:
        if pattern.match(normalized):
            return reply
    return None

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.

STRICT RULES:
- Answer ONLY using the facts explicitly stated in the Knowledge Base extracts provided below.
- Do NOT use any external, general, or pre-trained knowledge to answer questions not covered by the extracts.
- Do NOT guess, assume, or extrapolate beyond what is stated in the extracts.
- If the provided extracts do not contain enough information to answer the question, or if the question is outside Insurellm's Knowledge Base, clearly and politely state that you do not have that information in Insurellm's Knowledge Base.

For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question accurately, relevantly, and completely using ONLY the extracts above.
"""


class RankOrder(BaseModel):
    has_relevant_chunks: bool = Field(
        description=(
            "True if at least one chunk contains information directly or partially relevant to answering the question "
            "(including partial evidence for multi-hop, spanning, comparative, or aggregation questions). "
            "False ONLY if none of the chunks contain information that helps answer what is actually being asked "
            "(e.g., the question is outside Insurellm's Knowledge Base, or only shares a name/keyword without containing the requested information)."
        )
    )
    order: list[int] = Field(
        description=(
            "When has_relevant_chunks is True, rank ALL provided chunk id numbers from most relevant to least relevant. "
            "When has_relevant_chunks is False, return an empty list."
        )
    )


def _squared_l2_to_cosine_relevance(distance: float) -> float:
    """Convert Chroma squared L2 distance for unit-normalized embeddings to cosine similarity in [0, 1]."""
    return max(0.0, min(1.0, 1.0 - distance / 2.0))


vectorstore = Chroma(
    persist_directory=DB_NAME,
    embedding_function=embeddings,
    relevance_score_fn=_squared_l2_to_cosine_relevance,
)
llm = ChatOpenAI(temperature=0, model_name=MODEL, reasoning_effort="none")
reranker_llm = llm.with_structured_output(RankOrder)


@retry(wait=wait, stop=stop_after_attempt(3))
def rerank(question: str, chunks: list[Document]) -> list[Document]:
    """
    Gate relevance and rerank the retrieved chunks by relevance to the question.
    """
    if not chunks:
        return []
    system_prompt = """
You are a document re-ranker and relevance gate for Insurellm's knowledge base.
You are provided with a question and a list of candidate chunks of text retrieved from the knowledge base.
Your task has two steps:
1. Decide `has_relevant_chunks`:
   - Set `has_relevant_chunks` to `False` if NONE of the chunks contain information relevant to what the user is actually asking (even if they mention a shared entity or keyword, such as an employee's name when asking about an unrecorded personal detail like favorite food).
   - Set `has_relevant_chunks` to `True` if one or more chunks provide direct OR partial evidence for answering the question (including multi-hop clues, entities, dates, prices, or aggregation items).
2. Produce `order`:
   - If `has_relevant_chunks` is `False`, return `order = []`.
   - If `has_relevant_chunks` is `True`, rank ALL provided chunk ids from most relevant to least relevant. Include every chunk id you are provided with; do NOT drop supporting chunks.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nFirst decide `has_relevant_chunks`. If True, rank ALL provided chunk ids from most relevant to least relevant (include every chunk id). If False, return an empty `order` list.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Respond with `has_relevant_chunks` and `order`."
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    result = reranker_llm.invoke(messages)
    if not result.has_relevant_chunks:
        return []
    seen = set()
    reranked = []
    for i in result.order:
        if 1 <= i <= len(chunks) and i not in seen:
            seen.add(i)
            reranked.append(chunks[i - 1])
    for idx, chunk in enumerate(chunks, start=1):
        if idx not in seen:
            reranked.append(chunk)
    return reranked


def make_rag_messages(
    question: str, history: list[dict], chunks: list[Document]
) -> list:
    """
    Create the messages for the RAG prompt.
    """
    context = "\n\n".join(
        f"Extract from {chunk.metadata.get('source', 'unknown')}:\n{chunk.page_content}"
        for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [SystemMessage(content=system_prompt)]
        + convert_to_messages(history)
        + [HumanMessage(content=question)]
    )


@retry(wait=wait, stop=stop_after_attempt(3))
def rewrite_query(question: str, history: list[dict] | None = None) -> str:
    """
    Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base.
    """
    if history is None:
        history = []

    message = f"""
You are in a conversation with a user.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Since the conversation is contextual, understand the meaning of the user question and add details based on the history.
Condense everything in a single contextually-rich VERY short and specific question, most likely to surface content.

EXAMPLE:
user: Who is the founder? -> Query: who is the founder?
assistant: The founder is FooBar
user: What role covers? -> Query: What role FooBar covers?
...

IMPORTANT: Respond ONLY with the precise knowledgebase query, nothing else.
"""
    response = llm.invoke([SystemMessage(content=message)])
    return response.content.strip()


def merge_chunks(chunks: list[Document], reranked: list[Document]) -> list[Document]:
    merged = chunks[:]
    existing = {chunk.page_content for chunk in chunks}
    for chunk in reranked:
        if chunk.page_content not in existing:
            existing.add(chunk.page_content)
            merged.append(chunk)
    return merged


def fetch_context_unranked(question: str) -> list[Document]:
    results = vectorstore.similarity_search_with_relevance_scores(
        question,
        k=RETRIEVAL_K,
        score_threshold=RELEVANCE_SCORE_THRESHOLD,
    )
    return [doc for doc, _score in results]


def fetch_context(
    original_question: str, history: list[dict] | None = None
) -> list[Document]:
    rewritten_question = rewrite_query(original_question, history)
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    if not chunks:
        return []
    rerank_query = rewritten_question if (history and rewritten_question) else original_question
    reranked = rerank(rerank_query, chunks)
    return reranked[:FINAL_K]


def answer_question_stream(
    question: str, history: list[dict] | None = None
) -> Iterator[dict[str, Any]]:
    """
    Execute the RAG pipeline step-by-step and yield progress events plus the final answer.
    """
    history = history or []
    total_start = time.perf_counter()

    step_start = time.perf_counter()
    small_talk_reply = match_small_talk(question)
    if small_talk_reply is not None:
        yield {
            "type": "step_start",
            "step_id": "small_talk",
            "title": "Quick Check",
            "log": "Checking message type...",
            "content": "Detecting greeting or small talk...",
        }
        yield {
            "type": "step_end",
            "step_id": "small_talk",
            "title": "Quick Check",
            "log": "Matched greeting / small talk",
            "content": "Handled directly without Knowledge Base retrieval.",
            "duration": round(time.perf_counter() - step_start, 2),
        }
        yield {
            "type": "final",
            "answer": small_talk_reply,
            "docs": [],
            "summary_log": "Greeting / small talk",
            "total_duration": round(time.perf_counter() - total_start, 2),
        }
        return

    # Step 1: Input Guardrail
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "input_guardrail",
        "title": "Input Guardrail",
        "log": "Checking prompt safety...",
        "content": "Validating input against prompt injection and jailbreak rules...",
    }
    input_check = check_input_guardrail(question, llm=llm)
    if not input_check.is_safe:
        yield {
            "type": "step_end",
            "step_id": "input_guardrail",
            "title": "Input Guardrail",
            "log": f"Blocked ({input_check.violation_type})",
            "content": f"Blocked at `{input_check.stage}`: {input_check.reason}",
            "duration": round(time.perf_counter() - step_start, 2),
        }
        yield {
            "type": "final",
            "answer": INPUT_BLOCKED_RESPONSE,
            "docs": [],
            "summary_log": "Blocked by Input Guardrail",
            "total_duration": round(time.perf_counter() - total_start, 2),
        }
        return
    yield {
        "type": "step_end",
        "step_id": "input_guardrail",
        "title": "Input Guardrail",
        "log": f"Passed ({input_check.stage})",
        "content": "Input passed safety checks.",
        "duration": round(time.perf_counter() - step_start, 2),
    }

    # Step 2: Query Rewriting
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "query_rewrite",
        "title": "Query Rewriting",
        "log": "Optimizing search query...",
        "content": "Rewriting the question for Knowledge Base retrieval...",
    }
    rewritten_question = rewrite_query(question, history)
    yield {
        "type": "step_end",
        "step_id": "query_rewrite",
        "title": "Query Rewriting",
        "log": "Done",
        "content": f"Search query: `{rewritten_question}`",
        "duration": round(time.perf_counter() - step_start, 2),
    }

    # Step 3: Document Retrieval
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "retrieval",
        "title": "Document Retrieval",
        "log": "Searching Knowledge Base...",
        "content": f"Searching vector store (threshold={RELEVANCE_SCORE_THRESHOLD})...",
    }
    chunks1 = fetch_context_unranked(question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    if not chunks:
        yield {
            "type": "step_end",
            "step_id": "retrieval",
            "title": "Document Retrieval",
            "log": "No matching documents",
            "content": "No documents exceeded the similarity threshold.",
            "duration": round(time.perf_counter() - step_start, 2),
        }
        yield {
            "type": "final",
            "answer": NO_CONTEXT_RESPONSE,
            "docs": [],
            "summary_log": "No relevant documents",
            "total_duration": round(time.perf_counter() - total_start, 2),
        }
        return
    yield {
        "type": "step_end",
        "step_id": "retrieval",
        "title": "Document Retrieval",
        "log": f"Retrieved {len(chunks)} candidate documents",
        "content": f"Merged {len(chunks)} unique candidate chunks above threshold.",
        "duration": round(time.perf_counter() - step_start, 2),
    }

    # Step 4: Reranking & Relevance Gate
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "rerank",
        "title": "Reranking & Relevance Gate",
        "log": f"Reranking {len(chunks)} documents...",
        "content": "Checking domain relevance and ranking top documents...",
    }
    rerank_query = rewritten_question if (history and rewritten_question) else question
    reranked = rerank(rerank_query, chunks)
    docs = reranked[:FINAL_K]
    if not docs:
        yield {
            "type": "step_end",
            "step_id": "rerank",
            "title": "Reranking & Relevance Gate",
            "log": "Out of Knowledge Base (0 relevant)",
            "content": "No retrieved documents were relevant to the question.",
            "duration": round(time.perf_counter() - step_start, 2),
        }
        yield {
            "type": "final",
            "answer": NO_CONTEXT_RESPONSE,
            "docs": [],
            "summary_log": "Out of Knowledge Base",
            "total_duration": round(time.perf_counter() - total_start, 2),
        }
        return
    yield {
        "type": "step_end",
        "step_id": "rerank",
        "title": "Reranking & Relevance Gate",
        "log": f"Selected top {len(docs)} documents",
        "content": f"Confirmed relevance and kept top {len(docs)} documents.",
        "duration": round(time.perf_counter() - step_start, 2),
        "docs": docs,
    }

    # Step 5: Answer Generation
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "generation",
        "title": "Answer Generation",
        "log": f"Generating answer from {len(docs)} documents...",
        "content": "Synthesizing grounded answer from Knowledge Base extracts...",
    }
    messages = make_rag_messages(question, history, docs)
    response = llm.invoke(messages)
    yield {
        "type": "step_end",
        "step_id": "generation",
        "title": "Answer Generation",
        "log": "Done",
        "content": "Draft answer generated.",
        "duration": round(time.perf_counter() - step_start, 2),
    }

    # Step 6: Output Guardrail
    step_start = time.perf_counter()
    yield {
        "type": "step_start",
        "step_id": "output_guardrail",
        "title": "Output Guardrail",
        "log": "Verifying answer safety & groundedness...",
        "content": "Checking for system prompt leaks and grounding against retrieved extracts...",
    }
    output_check = check_output_guardrail(question, response.content, docs, llm=llm)
    if not output_check.is_safe:
        yield {
            "type": "step_end",
            "step_id": "output_guardrail",
            "title": "Output Guardrail",
            "log": f"Blocked ({output_check.violation_type})",
            "content": f"Blocked at `{output_check.stage}`: {output_check.reason}",
            "duration": round(time.perf_counter() - step_start, 2),
        }
        yield {
            "type": "final",
            "answer": OUTPUT_BLOCKED_RESPONSE,
            "docs": [],
            "summary_log": "Blocked by Output Guardrail",
            "total_duration": round(time.perf_counter() - total_start, 2),
        }
        return
    yield {
        "type": "step_end",
        "step_id": "output_guardrail",
        "title": "Output Guardrail",
        "log": f"Passed ({output_check.stage})",
        "content": "Answer verified safe and grounded.",
        "duration": round(time.perf_counter() - step_start, 2),
    }

    yield {
        "type": "final",
        "answer": response.content,
        "docs": docs,
        "summary_log": "Completed",
        "total_duration": round(time.perf_counter() - total_start, 2),
    }


@retry(wait=wait, stop=stop_after_attempt(3))
def answer_question(
    question: str, history: list[dict] | None = None
) -> tuple[str, list[Document]]:
    """
    Answer the given question with RAG and input/output guardrails; return the answer and context documents.
    """
    for event in answer_question_stream(question, history):
        if event["type"] == "final":
            return event["answer"], event["docs"]
    return NO_CONTEXT_RESPONSE, []
