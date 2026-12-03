from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

# Input schemas
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        ...,
        description="Toàn bộ lịch sử hội thoại theo thứ tự thời gian; tin nhắn cuối cùng phải có role='user'.",
    )
    stream: bool = Field(
        default=True,
        description="True: trả về Server-Sent Events (SSE) theo từng bước pipeline; False: trả JSON 1 lần khi hoàn tất.",
    )

# Output schemas
class DocumentItem(BaseModel):
    source: str
    doc_type: str = ""
    chunk_index: Optional[int] = None
    content: str


class StepSummary(BaseModel):
    step_id: str
    title: str
    log: str
    content: str
    duration: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    docs: list[DocumentItem]
    summary_log: str
    total_duration: float
    steps: list[StepSummary]


class HealthResponse(BaseModel):
    status: str
    vector_count: int


def serialize_document(doc: Any) -> dict[str, Any]:
    """Chuyển LangChain Document (hoặc dict) thành dict thuần có thể json.dumps()."""
    if isinstance(doc, dict):
        return {
            "source": str(doc.get("source", "unknown")),
            "doc_type": str(doc.get("doc_type", "")),
            "chunk_index": doc.get("chunk_index"),
            "content": str(doc.get("content", "")),
        }

    metadata = getattr(doc, "metadata", None) or {}
    return {
        "source": str(metadata.get("source", "unknown")),
        "doc_type": str(metadata.get("doc_type", "")),
        "chunk_index": metadata.get("chunk_index"),
        "content": str(getattr(doc, "page_content", "")),
    }


def serialize_event(event: dict[str, Any]) -> dict[str, Any]:
    """Chuyển đổi event từ answer_question_stream() sang dạng JSON-safe."""
    serialized = dict(event)
    if "docs" in serialized and serialized["docs"] is not None:
        serialized["docs"] = [serialize_document(d) for d in serialized["docs"]]
    return serialized


def split_conversation(messages: list[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
    """Tách danh sách messages chuẩn OpenAI thành (question, history) cho RAG pipeline."""
    if not messages:
        raise ValueError("messages không được để trống.")

    last_msg = messages[-1]
    if last_msg.role != "user":
        raise ValueError("Tin nhắn cuối cùng trong messages phải có role='user'.")

    question = last_msg.content.strip()
    if not question:
        raise ValueError("Nội dung câu hỏi mới nhất không được để trống.")

    history = [
        {"role": m.role, "content": m.content}
        for m in messages[:-1]
        if m.content and m.content.strip()
    ]
    return question, history
