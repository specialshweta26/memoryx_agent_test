"""The Memoryx memory layer, through its public REST API.

Everything the agent needs from Memoryx, one method per call. Base URL
``{MEMORYX_URL}/api/v1/agent``, header ``Authorization: Bearer lwk_…``.
Full API description: ``{MEMORYX_URL}/api/v1/agent/openapi.json``.

Two brains:

- **Organisation brain** (shared): the SOPs loaded into a project, searched
  as passages and knowledge-graph facts; approved support lessons.
- **Customer brain** (one per customer): with a *service key*, every call
  carries the customer's id as ``userId`` and Memoryx keeps each customer's
  memory apart.

Observability: every call also carries the current conversation's id
(``conversationId``, and ``sessionId`` so Memoryx groups what it learns per
conversation), set with :func:`conversation`. Memoryx logs each memory call
with the user, agent, session and conversation (Admin console → Agent
activity, or ``GET /api/v1/agent/activity``).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator
from urllib.parse import quote

import httpx

SOP_FOLDER = "raw/sources/sops/"

_CONVERSATION: ContextVar[str] = ContextVar("memoryx_conversation", default="")


@contextmanager
def conversation(conversation_id: str) -> Iterator[None]:
    """Label every Memoryx call made inside with this conversation id."""
    token = _CONVERSATION.set(conversation_id)
    try:
        yield
    finally:
        _CONVERSATION.reset(token)


class MemoryxError(RuntimeError):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class Memoryx:
    def __init__(self, url: str, key: str, project: str = "current", *, agent_id: str = "support-agent",
                 transport: httpx.BaseTransport | None = None, timeout: float = 60):
        if not key:
            raise ValueError("A Memoryx API key is required")
        self.project = quote(project, safe="")
        self.agent_id = agent_id
        self.http = httpx.Client(base_url=f"{url.rstrip('/')}/api/v1/agent", headers={"Authorization": f"Bearer {key}"},
                                 timeout=timeout, transport=transport)

    def call(self, method: str, path: str, body: dict[str, Any] | None = None, params: dict[str, str] | None = None) -> dict[str, Any]:
        current = _CONVERSATION.get()
        if current:
            ids = {"conversationId": current, "sessionId": current}
            if body is not None:
                body = {**ids, **body}
            else:
                params = {**ids, **(params or {})}
        response = self.http.request(method, path, json=body, params=params)
        try:
            data = response.json() if response.content else {}
        except ValueError:
            data = {"error": response.text[:200]}
        if response.status_code >= 400 or data.get("ok") is False:
            raise MemoryxError(f"{method} {path}: HTTP {response.status_code}: {data.get('error', response.reason_phrase)}", response.status_code)
        return data

    def _p(self, suffix: str) -> str:
        return f"/projects/{self.project}{suffix}"

    # ── Organisation brain ────────────────────────────────────────────────

    def search_sops(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """SOP passages and the knowledge-graph facts drawn from them (other documents are dropped)."""
        body = {"query": query, "topK": top_k, "maxChars": 1500, "preferPaths": [SOP_FOLDER]}
        hits = self.call("POST", self._p("/sources/search"), body).get("results", [])
        return [h for h in hits if str(h.get("path", "")).startswith((SOP_FOLDER, "kg:"))]

    def search_lessons(self, query: str, user_id: str, limit: int = 4) -> list[dict[str, Any]]:
        """Approved organisation and team memory (support lessons)."""
        body = {"query": query, "userId": user_id, "limit": limit, "scopes": ["org", "team"]}
        return self.call("POST", "/org/memories/search", body).get("memories", [])

    def propose_lesson(self, content: str, user_id: str) -> str:
        """Propose a lesson for everyone; returns ``PROPOSE`` (waits for an admin) or ``ADD``."""
        results = self.call("POST", "/org/memories", {"content": content, "visibility": "org", "userId": user_id, "kind": "procedure"}).get("results", [])
        return "PROPOSE" if any(r.get("event") == "PROPOSE" for r in results) else "ADD"

    # ── Customer brain ────────────────────────────────────────────────────

    def customer_context(self, query: str, user_id: str, max_tokens: int = 800) -> str:
        """Prompt-ready text: what this customer told us, relevant to the query."""
        body = {"query": query, "userId": user_id, "agentId": self.agent_id, "scopes": ["user"], "maxTokens": max_tokens}
        return self.call("POST", self._p("/context"), body).get("result", {}).get("context", "")

    def search_memory(self, query: str, user_id: str, limit: int = 8) -> list[dict[str, Any]]:
        return self.call("POST", self._p("/memories/search"), {"query": query, "userId": user_id, "agentId": self.agent_id, "limit": limit}).get("memories", [])

    def search_messages(self, query: str, user_id: str, limit: int = 12) -> list[dict[str, Any]]:
        """Messages Memoryx kept from earlier conversations (the customer's and, with
        ``assistant: true``, the agent's), most relevant to ``query`` first."""
        body = {"query": query or "conversation", "userId": user_id, "agentId": self.agent_id, "limit": limit}
        return self.call("POST", self._p("/memories/search"), body).get("messages", [])

    def list_memories(self, user_id: str) -> list[dict[str, Any]]:
        return self.call("GET", self._p("/memories"), params={"userId": user_id, "agentId": self.agent_id}).get("memories", [])

    def remember(self, content: str, user_id: str) -> None:
        """Store one statement as written."""
        self.call("POST", self._p("/memories"), {"content": content, "userId": user_id, "agentId": self.agent_id})

    def capture_turn(self, user_text: str, reply: str, user_id: str) -> str | None:
        """Store a finished turn; Memoryx extracts what is worth remembering in the background.

        ``assistant: true`` keeps the agent's replies too, and remembers what it
        told or offered the customer (store credit, a replacement, a ticket), so
        a later conversation knows what was promised. Without it Memoryx keeps
        only what the customer said.

        Returns the event id (``GET …/memories/events/{id}`` reports when it finished)."""
        messages = [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
        body = {"messages": messages, "userId": user_id, "agentId": self.agent_id, "infer": True, "async": True, "assistant": True}
        return self.call("POST", self._p("/memories"), body).get("eventId")

    def capture_status(self, event_id: str) -> str:
        """``PENDING``, ``SUCCEEDED`` or ``FAILED``."""
        data = self.call("GET", self._p(f"/memories/events/{quote(event_id, safe='')}"))
        return str(data.get("status") or data.get("event", {}).get("status") or "")

    def forget_customer(self, user_id: str) -> int:
        """Erase everything remembered about one customer (right to erasure)."""
        return int(self.call("DELETE", self._p("/memories"), params={"userId": user_id}).get("deleted", 0))

    # ── Loading SOPs (needs a key with knowledge:write) ───────────────────

    def sync_documents(self, connector: str, table: str, upserts: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
        body = {"table": table, "upserts": upserts, "deletes": [], "runId": run_id}
        return self.call("POST", self._p(f"/sync/{quote(connector, safe='')}"), body)

    def sync_finish(self, connector: str, table: str, run_id: str) -> dict[str, Any]:
        return self.call("POST", self._p(f"/sync/{quote(connector, safe='')}/finish"), {"table": table, "runId": run_id})

    # ── Checks ────────────────────────────────────────────────────────────

    def projects(self) -> list[dict[str, Any]]:
        return self.call("GET", "/projects").get("projects", [])
