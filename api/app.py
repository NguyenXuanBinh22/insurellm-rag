from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import queue
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentItem,
    HealthResponse,
    StepSummary,
    serialize_event,
    split_conversation,
)
from my_implementation.answer import answer_question_stream, vectorstore

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("insurellm.api")

# Sentinel độc nhất đánh dấu generator chạy trong thread riêng đã kết thúc
_SENTINEL = object()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        vector_count = vectorstore._collection.count()
        logger.info("Insurellm RAG API started. ChromaDB loaded with %d vectors.", vector_count)
    except Exception as exc:
        logger.warning("Insurellm RAG API started, but failed to count ChromaDB vectors: %s", exc)
    yield
    logger.info("Insurellm RAG API shutting down.")


app = FastAPI(
    title="Insurellm RAG API",
    description=(
        "FastAPI + Server-Sent Events (SSE) backend cho hệ thống hỏi đáp Advanced RAG của Insurellm "
        "(Small-talk, Input/Output Guardrails, Query Rewriting, Dual Retrieval, LLM Reranking & OOD Gate)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_env = os.getenv("CORS_ORIGINS", "*").strip()
cors_origins = ["*"] if cors_origins_env == "*" else [o.strip() for o in cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


def _run_pipeline_in_thread(
    question: str,
    history: list[dict[str, str]],
    out_queue: queue.Queue[Any],
) -> None:
    """Chạy answer_question_stream() (sync, blocking) trong thread riêng.

    Vì pipeline RAG thực hiện các lời gọi HTTP blocking (OpenAI LLM/Embedding)
    và truy vấn ChromaDB, chạy trực tiếp trong `async def` sẽ block Event Loop
    của Uvicorn và khiến các event SSE bị dồn cục. Đẩy từng event đã serialize
    qua queue.Queue giúp Uvicorn flush dữ liệu tới client ngay khi xong mỗi bước.
    """
    try:
        for raw_event in answer_question_stream(question, history):
            out_queue.put(serialize_event(raw_event))
    except Exception as exc:
        logger.exception("Lỗi trong quá trình chạy RAG pipeline")
        out_queue.put({"type": "error", "error": str(exc)})
    finally:
        out_queue.put(_SENTINEL)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    vector_count = vectorstore._collection.count()
    return HealthResponse(status="ok", vector_count=vector_count)


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Hỏi đáp RAG đa lượt (hỗ trợ SSE streaming và JSON)",
)
async def chat_endpoint(req: ChatRequest):
    try:
        question, history = split_conversation(req.messages)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    if req.stream:
        async def event_generator():
            out_queue: queue.Queue[Any] = queue.Queue()
            worker = threading.Thread(
                target=_run_pipeline_in_thread,
                args=(question, history, out_queue),
                daemon=True,
            )
            worker.start()

            loop = asyncio.get_running_loop()

            try:
                while True:
                    event = await loop.run_in_executor(None, out_queue.get)
                    if event is _SENTINEL:
                        break
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

                yield "data: [DONE]\n\n"
            except Exception as exc:
                logger.exception("Lỗi khi truyền luồng SSE")
                err_payload = {"type": "error", "error": str(exc)}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    def _run_non_stream() -> ChatResponse:
        steps: list[StepSummary] = []
        final_answer = ""
        final_docs: list[DocumentItem] = []
        summary_log = ""
        total_duration = 0.0

        for raw_event in answer_question_stream(question, history):
            event = serialize_event(raw_event)
            event_type = event.get("type")
            if event_type == "step_end":
                steps.append(
                    StepSummary(
                        step_id=str(event.get("step_id", "")),
                        title=str(event.get("title", "")),
                        log=str(event.get("log", "")),
                        content=str(event.get("content", "")),
                        duration=event.get("duration"),
                    )
                )
            elif event_type == "final":
                final_answer = str(event.get("answer", ""))
                final_docs = [DocumentItem(**d) for d in (event.get("docs") or [])]
                summary_log = str(event.get("summary_log", ""))
                total_duration = float(event.get("total_duration", 0.0))

        return ChatResponse(
            answer=final_answer,
            docs=final_docs,
            summary_log=summary_log,
            total_duration=total_duration,
            steps=steps,
        )

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _run_non_stream)
        return JSONResponse(content=result.model_dump())
    except Exception as exc:
        logger.exception("Lỗi ở nhánh non-stream /chat")
        return JSONResponse(status_code=500, content={"error": str(exc)})
