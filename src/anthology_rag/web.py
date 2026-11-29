import uuid

import gradio as gr
import uvicorn
from fastapi import FastAPI
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from anthology_rag.cli import load_graph
from anthology_rag.config import WEB_HOST, WEB_PORT


class ChatRequest(BaseModel):
    message: str
    # Omit to start a new conversation; send the returned id to continue it.
    thread_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    # Search filters the model derived; None when the message was not a paper search.
    filters: dict | None = None


def create_app(graph: CompiledStateGraph) -> FastAPI:
    app = FastAPI(title="ACL Anthology RAG")

    def ask(message: str, thread_id: str) -> tuple[str, dict | None]:
        # Only the new message is passed in; earlier turns come from the checkpointer.
        result = graph.invoke(
            {"messages": [("user", message)]}, {"configurable": {"thread_id": thread_id}}
        )
        filters = None if result["is_chat"] else result["filters"].model_dump(exclude_defaults=True)
        return result["messages"][-1].content, filters

    # Plain `def`: FastAPI runs it in a worker thread, so the blocking LLM call does not
    # stall the event loop.
    @app.post("/chat")
    def chat(request: ChatRequest) -> ChatResponse:
        thread_id = request.thread_id or str(uuid.uuid4())
        reply, filters = ask(request.message, thread_id)
        return ChatResponse(thread_id=thread_id, reply=reply, filters=filters)

    # Browser sessions map to graph threads. Gradio passes an empty history for a new or
    # cleared chat, which starts a new thread.
    threads: dict[str, str] = {}

    def respond(message: str, history: list, request: gr.Request) -> str:
        if not history or request.session_hash not in threads:
            threads[request.session_hash] = str(uuid.uuid4())
        reply, filters = ask(message, threads[request.session_hash])
        return reply if filters is None else f"[search] {filters}\n\n{reply}"

    ui = gr.ChatInterface(respond, title="ACL Anthology RAG")
    return gr.mount_gradio_app(app, ui, path="/")


def main() -> None:
    uvicorn.run(create_app(load_graph()), host=WEB_HOST, port=WEB_PORT)
