"""The REST client sends the right requests and reads the answers."""

from __future__ import annotations

import pytest

from support_agent.memoryx import Memoryx, MemoryxError


def test_sop_search_keeps_only_sop_passages_and_facts(memoryx, server):
    hits = memoryx.search_sops("parcel lost")
    assert [h["path"] for h in hits] == ["raw/sources/sops/support/sop-shp-01.md", "kg:facts"]
    method, path, body, _ = server.requests[-1]
    assert (method, path) == ("POST", "/projects/ws_demo/sources/search")
    assert body["preferPaths"] == ["raw/sources/sops/"]


def test_customer_calls_carry_user_and_agent_id(memoryx, server):
    memoryx.remember("Email only, never phone.", "cus_1")
    memoryx.search_memory("contact", "cus_1")
    memoryx.customer_context("contact", "cus_1")
    for _, _, body, _ in server.requests:
        assert body["userId"] == "cus_1"
        assert body["agentId"] == "support-agent"
    assert server.calls("/context")[0][2]["scopes"] == ["user"], "customer context reads only the customer's memory"


def test_capture_sends_the_turn_for_extraction(memoryx, server):
    assert memoryx.capture_turn("Where is my order?", "It is in transit.", "cus_1") == "evt_1"
    body = server.calls("/memories")[-1][2]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["infer"] and body["async"]
    assert body["assistant"] is True, "the agent's replies (offers, promises) are remembered too"


def test_lessons_are_proposals(memoryx):
    assert memoryx.propose_lesson("SOP-SHP-01 doesn't cover parcels held at customs.", "cus_1") == "PROPOSE"


def test_forget_customer_erases_their_memory(memoryx, server):
    memoryx.remember("Lives in Leeds.", "cus_2")
    assert memoryx.forget_customer("cus_2") == 1
    assert server.calls("/memories")[-1][3] == {"userId": "cus_2"}


def test_errors_carry_the_status_and_message(memoryx):
    with pytest.raises(MemoryxError, match="knowledge:write") as err:
        memoryx.sync_documents("sops", "support", [], "run")
    assert err.value.status == 403


def test_a_key_is_required():
    with pytest.raises(ValueError):
        Memoryx("https://memoryx.test", "")
