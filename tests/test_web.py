"""The local web UI's API, with a fake Memoryx and a scripted model."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from support_agent.web import create_app
from tests.conftest import ScriptedModel


@pytest.fixture
def model() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def client(memoryx, model) -> TestClient:
    return TestClient(create_app(memoryx, lambda: model, server="https://memoryx.test", project="ws_demo"))


def test_page_and_info(client):
    assert "Acme Outdoor support agent" in client.get("/").text
    info = client.get("/api/info").json()
    assert info["project"] == "ws_demo"
    assert [c["id"] for c in info["customers"]] == ["cus_1001", "cus_1002"]


def test_chat_returns_reply_tools_and_brains(client, model, server):
    model.replies += [
        AIMessage(content="", tool_calls=[{"name": "get_order_status", "args": {"order_id": "ORD-5003"}, "id": "c1"}]),
        AIMessage(content="Your parcel is treated as lost: replacement or refund?"),
    ]
    r = client.post("/api/chat", json={"customer": "cus_1002", "message": "Where are my boots?"}).json()
    assert r["reply"].startswith("Your parcel is treated as lost")
    assert r["tools"] == ["get_order_status"]
    assert "treat the parcel as lost" in r["sops"]
    assert r["conversation"]
    assert server.calls("/context")[0][2]["userId"] == "cus_1002"


def test_a_conversation_keeps_its_history(client, model):
    model.replies += [AIMessage(content="first"), AIMessage(content="second")]
    first = client.post("/api/chat", json={"customer": "cus_1001", "message": "hello"}).json()
    client.post("/api/chat", json={"customer": "cus_1001", "message": "again", "conversation": first["conversation"]})
    assert [m.content for m in model.prompts[1] if m.type == "human"] == ["hello", "again"]


def test_memory_list_and_forget(client, memoryx):
    memoryx.remember("Email only.", "cus_1002")
    shown = client.get("/api/memory/cus_1002?q=boots").json()
    assert [m["content"] for m in shown["memories"]] == ["Email only."]
    assert [m["speaker"] for m in shown["messages"]] == ["user", "assistant"], "the agent's side of the conversation is shown too"
    assert client.delete("/api/memory/cus_1002").json() == {"deleted": 1}
    assert client.get("/api/memory/cus_1002").json()["memories"] == []


def test_unknown_customer_and_empty_message(client):
    assert client.post("/api/chat", json={"customer": "cus_9", "message": "hi"}).status_code == 404
    assert client.post("/api/chat", json={"customer": "cus_1001", "message": "  "}).status_code == 400
    assert client.get("/api/memory/cus_9").status_code == 404
