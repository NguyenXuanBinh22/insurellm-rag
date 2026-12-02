import copy
import uuid
import gradio as gr
from dotenv import load_dotenv

from my_implementation.answer import answer_question_stream

load_dotenv(override=True)


def format_context(context):
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"
    if not context:
        return result + "*No Knowledge Base context used for this response.*"
    for doc in context:
        result += f"<span style='color: #ff7800;'>Source: {doc.metadata['source']}</span>\n\n"
        result += doc.page_content + "\n\n"
    return result


def extract_chat_history(history: list[dict]) -> list[dict]:
    """Return only plain user/assistant conversation turns, excluding pipeline thought cards."""
    cleaned: list[dict] = []
    for msg in history:
        metadata = msg.get("metadata")
        if isinstance(metadata, dict) and metadata.get("title"):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            cleaned.append({"role": role, "content": content})
    return cleaned


def chat(history):
    history = list(history)
    insert_idx = len(history)
    last_message = history[-1]["content"]
    prior = extract_chat_history(history[:-1])

    parent_id = f"rag-{uuid.uuid4().hex[:8]}"
    parent_msg = {
        "role": "assistant",
        "content": "",
        "metadata": {
            "title": "RAG Pipeline",
            "id": parent_id,
            "status": "pending",
            "log": "Running...",
        },
    }
    history.append(parent_msg)
    step_messages: dict[str, dict] = {}
    current_context_html = "*Searching Knowledge Base...*"
    yield copy.deepcopy(history), current_context_html

    for event in answer_question_stream(last_message, prior):
        event_type = event["type"]
        if event_type == "step_start":
            step_msg = {
                "role": "assistant",
                "content": event["content"],
                "metadata": {
                    "title": event["title"],
                    "id": f"{parent_id}-{event['step_id']}",
                    "parent_id": parent_id,
                    "status": "pending",
                    "log": event["log"],
                },
            }
            step_messages[event["step_id"]] = step_msg
            parent_msg["metadata"]["log"] = f"{event['title']}: {event['log']}"
            history.append(step_msg)
            yield copy.deepcopy(history), current_context_html
        elif event_type == "step_end":
            step_msg = step_messages[event["step_id"]]
            step_msg["content"] = event["content"]
            step_msg["metadata"]["status"] = "done"
            step_msg["metadata"]["log"] = event["log"]
            step_msg["metadata"]["duration"] = event["duration"]
            if event.get("docs") is not None:
                current_context_html = format_context(event["docs"])
            yield copy.deepcopy(history), current_context_html
        elif event_type == "final":
            parent_msg["metadata"]["status"] = "done"
            parent_msg["metadata"]["duration"] = event["total_duration"]
            parent_msg["metadata"]["log"] = event["summary_log"]
            history.insert(insert_idx, {"role": "assistant", "content": event["answer"]})
            yield copy.deepcopy(history), format_context(event["docs"])


def main():
    def put_message_in_chatbot(message, history):
        return "", history + [{"role": "user", "content": message}]

    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="Insurellm Expert Assistant", theme=theme) as ui:
        gr.Markdown("# 🏢 Insurellm Expert Assistant\nAsk me anything about Insurellm!")

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(
                    label="💬 Conversation", height=600, type="messages", show_copy_button=True
                )
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask anything about Insurellm...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=600,
                )

        message.submit(
            put_message_in_chatbot, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(chat, inputs=chatbot, outputs=[chatbot, context_markdown])

    ui.launch(inbrowser=True, share=True)


if __name__ == "__main__":
    main()
