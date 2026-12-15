"""A local web UI for the support agent.

    support-agent-ui                 # then open http://127.0.0.1:8000

Reads the same settings as the CLI (.env in the working directory). The page
lets you pick a demo customer, chat, and see what each brain gave the agent,
the tools it called, and what Memoryx remembers about the customer.
"""

from __future__ import annotations

import argparse
import uuid
from importlib.resources import files
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from support_agent.agent import ask, build_agent
from support_agent.backend import CUSTOMERS
from support_agent.config import Settings
from support_agent.memoryx import Memoryx, MemoryxError


class ChatIn(BaseModel):
    customer: str
    message: str
    conversation: str | None = None


def create_app(memoryx: Memoryx, llm_factory: Callable[[], Any], *, server: str = "", project: str = "") -> FastAPI:
    """The app; ``memoryx`` and ``llm_factory`` are injected so tests can use fakes."""
    app = FastAPI(title="Memoryx support agent")
    graphs: dict[str, Any] = {}
    llm_holder: dict[str, Any] = {}

    def graph_for(customer: str) -> Any:
        if customer not in CUSTOMERS:
            raise HTTPException(404, f"Unknown customer {customer}")
        if customer not in graphs:
            if "llm" not in llm_holder:
                llm_holder["llm"] = llm_factory()
            graphs[customer] = build_agent(memoryx, customer, llm_holder["llm"])
        return graphs[customer]

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return files("support_agent").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        customers = [{"id": c["id"], "name": c["name"], "tier": c["tier"], "city": c["city"]} for c in CUSTOMERS.values()]
        return {"server": server, "project": project, "customers": customers}

    @app.post("/api/chat")
    def chat(body: ChatIn) -> dict[str, Any]:
        text = body.message.strip()
        if not text:
            raise HTTPException(400, "Empty message")
        conversation = body.conversation or uuid.uuid4().hex
        try:
            turn = ask(graph_for(body.customer), text, f"{body.customer}:{conversation}")
        except MemoryxError as err:
            raise HTTPException(502, f"Memoryx: {err}") from err
        return {
            "conversation": conversation,
            "reply": turn.reply,
            "tools": turn.tools_called,
            "sops": turn.sops,
            "customerMemory": turn.customer_memory,
        }

    @app.get("/api/memory/{customer}")
    def memory(customer: str, q: str = "") -> dict[str, Any]:
        """What Memoryx keeps about the customer: extracted memories, and the
        messages it kept (customer and agent), most relevant to ``q`` first."""
        graph_for(customer)
        try:
            memories = [{"id": m.get("id"), "content": m.get("content"), "createdAt": m.get("createdAt")} for m in memoryx.list_memories(customer)]
            messages = [
                {"speaker": m.get("speaker"), "content": m.get("content"), "sessionId": m.get("sessionId")}
                for m in memoryx.search_messages(q, customer)
            ]
            return {"memories": memories, "messages": messages}
        except MemoryxError as err:
            raise HTTPException(502, f"Memoryx: {err}") from err

    @app.delete("/api/memory/{customer}")
    def forget(customer: str) -> dict[str, Any]:
        graph_for(customer)
        try:
            return {"deleted": memoryx.forget_customer(customer)}
        except MemoryxError as err:
            raise HTTPException(502, f"Memoryx: {err}") from err

    return app


def main() -> None:
    import uvicorn

    from support_agent.llm import chat_model

    parser = argparse.ArgumentParser(description="Local web UI for the support agent")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    settings = Settings.from_env()
    settings.require("service_key", "llm_api_key")
    memoryx = Memoryx(settings.memoryx_url, settings.service_key, settings.project)
    app = create_app(memoryx, lambda: chat_model(settings), server=settings.memoryx_url, project=settings.project)
    print(f"Support agent UI on http://{args.host}:{args.port}  (Memoryx: {settings.memoryx_url}, project {settings.project})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
