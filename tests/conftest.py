"""Shared fakes for the offline tests: a Memoryx server and a scripted chat model."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage

from support_agent.memoryx import Memoryx


class FakeMemoryxServer:
    """Answers like the Memoryx agent API and records every request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, Any], dict[str, str]]] = []
        self.memories: dict[str, list[str]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        params = dict(request.url.params)
        path = request.url.path.removeprefix("/api/v1/agent")
        self.requests.append((request.method, path, body, params))
        user = body.get("userId") or params.get("userId", "")
        if path.endswith("/sources/search"):
            return httpx.Response(200, json={"ok": True, "results": [
                {"path": "raw/sources/sops/support/sop-shp-01.md", "snippet": "5. No carrier scan for 7 days: treat the parcel as lost."},
                {"path": "raw/sources/catalog/boots.html", "snippet": "<svg>…</svg>"},
                {"path": "kg:facts", "snippet": "- Agents may refund up to USD 200. [sop-ret-01.md]"},
            ]})
        if path == "/org/memories/search":
            return httpx.Response(200, json={"ok": True, "memories": []})
        if path == "/org/memories":
            return httpx.Response(200, json={"ok": True, "results": [{"id": 9, "event": "PROPOSE"}]})
        if path.endswith("/context"):
            known = self.memories.get(user, [])
            return httpx.Response(200, json={"ok": True, "result": {"context": "\n".join(f"- {m}" for m in known)}})
        if path.endswith("/memories/search"):
            kept = [{"speaker": "user", "content": "Where are my boots?"}, {"speaker": "assistant", "content": "Treated as lost: replacement or refund."}]
            return httpx.Response(200, json={"ok": True, "memories": [{"id": i, "content": m} for i, m in enumerate(self.memories.get(user, []))], "messages": kept if self.memories.get(user) else []})
        if path.endswith("/memories") and request.method == "POST":
            if "content" in body:
                self.memories.setdefault(user, []).append(body["content"])
                return httpx.Response(200, json={"ok": True, "results": [{"id": 1, "event": "ADD"}]})
            return httpx.Response(200, json={"ok": True, "results": [], "eventId": "evt_1", "status": "PENDING"})
        if path.endswith("/memories") and request.method == "GET":
            return httpx.Response(200, json={"ok": True, "memories": [{"id": i, "content": m} for i, m in enumerate(self.memories.get(user, []))]})
        if path.endswith("/memories") and request.method == "DELETE":
            return httpx.Response(200, json={"ok": True, "deleted": len(self.memories.pop(user, []))})
        if "/sync/" in path:
            return httpx.Response(403, json={"ok": False, "error": "This API key lacks the 'knowledge:write' scope"})
        return httpx.Response(404, json={"ok": False, "error": "Not found"})

    def calls(self, suffix: str) -> list[tuple[str, str, dict[str, Any], dict[str, str]]]:
        return [r for r in self.requests if r[1].endswith(suffix)]


class ScriptedModel:
    """A chat model that returns scripted messages (tool calls, then an answer)."""

    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.prompts: list[list[Any]] = []
        self.tool_names: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "ScriptedModel":
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> AIMessage:
        self.prompts.append(messages)
        return self.replies.pop(0)


@pytest.fixture
def server() -> FakeMemoryxServer:
    return FakeMemoryxServer()


@pytest.fixture
def memoryx(server: FakeMemoryxServer) -> Memoryx:
    return Memoryx("https://memoryx.test", "lwk_test", "ws_demo", transport=httpx.MockTransport(server))
