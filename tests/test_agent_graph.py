"""The LangGraph flow: recall both brains, call tools, answer, then learn."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage

from support_agent.agent import ask, build_agent
from tests.conftest import ScriptedModel


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_one_turn_recalls_both_brains_uses_tools_and_learns(memoryx, server):
    model = ScriptedModel(
        tool_call("get_order_status", {"order_id": "ORD-5003"}),
        AIMessage(content="No scan for 8 days, so per SOP-SHP-01 your parcel is lost: replacement or refund?"),
    )
    graph = build_agent(memoryx, "cus_1002", model)
    turn = ask(graph, "My boots haven't arrived.", "thread-1")

    assert turn.tools_called == ["get_order_status"]
    assert "lost" in turn.reply
    # Organisation brain in the prompt: the SOP passage, not the unrelated HTML.
    system = model.prompts[0][0].content
    assert "treat the parcel as lost" in system and "<svg>" not in system
    # Recall read the customer's own memory only; learn sent the turn back.
    assert server.calls("/context")[0][2]["userId"] == "cus_1002"
    captured = [b for _, p, b, _ in server.calls("/memories") if "messages" in b]
    assert len(captured) == 1 and captured[0]["userId"] == "cus_1002"
    assert captured[0]["messages"][1]["content"] == turn.reply


def test_tool_results_reach_the_model(memoryx):
    model = ScriptedModel(tool_call("get_order_status", {"order_id": "ORD-5003"}), AIMessage(content="done"))
    ask(build_agent(memoryx, "cus_1002", model), "status?", "t")
    tool_message = model.prompts[1][-1]
    assert tool_message.type == "tool" and '"days_since_last_scan": 8' in tool_message.content


def test_company_systems_are_bound_to_the_signed_in_customer(memoryx):
    model = ScriptedModel(tool_call("get_order_status", {"order_id": "ORD-5003"}), AIMessage(content="ok"))
    ask(build_agent(memoryx, "cus_1001", model), "What about Daniel's order ORD-5003?", "t")
    assert "No order ORD-5003 on this customer's account" in model.prompts[1][-1].content


def test_remembered_facts_come_back_in_the_next_conversation(memoryx):
    first = ScriptedModel(tool_call("remember_about_customer", {"fact": "Contact by email only."}), AIMessage(content="Noted."))
    ask(build_agent(memoryx, "cus_1002", first), "Only email me, please.", "conversation-1")
    second = ScriptedModel(AIMessage(content="By email."))
    turn = ask(build_agent(memoryx, "cus_1002", second), "How do you contact me?", "conversation-2")
    assert "Contact by email only." in turn.customer_memory


def test_customers_do_not_share_memory(memoryx):
    ask(build_agent(memoryx, "cus_1002", ScriptedModel(tool_call("remember_about_customer", {"fact": "Email only."}), AIMessage(content="ok"))), "x", "a")
    turn = ask(build_agent(memoryx, "cus_1001", ScriptedModel(AIMessage(content="ok"))), "How do you contact Daniel?", "b")
    assert "Email only." not in turn.customer_memory


def test_memory_user_can_differ_from_the_customer_id(memoryx, server):
    ask(build_agent(memoryx, "cus_1002", ScriptedModel(AIMessage(content="ok")), memory_user="tenant-7:cus_1002"), "hi", "t")
    assert server.calls("/context")[0][2]["userId"] == "tenant-7:cus_1002"


def test_the_agent_has_every_tool(memoryx):
    model = ScriptedModel(AIMessage(content="ok"))
    build_agent(memoryx, "cus_1001", model)
    assert set(model.tool_names) == {
        "get_customer_details", "get_order_status", "get_return_details", "escalate", "get_ticket_status",
        "search_sops", "propose_support_lesson", "search_customer_memory", "remember_about_customer",
    }


def test_escalation_opens_a_ticket_and_the_turn_goes_to_memoryx(memoryx, server):
    model = ScriptedModel(tool_call("escalate", {"reason": "Refund above USD 200", "order_id": "ORD-5001"}), AIMessage(content="Escalated: ticket T2-X."))
    ask(build_agent(memoryx, "cus_1001", model), "Refund me 300 dollars.", "t1")
    ticket = json.loads(model.prompts[1][-1].content)
    assert ticket["id"].startswith("T2-") and ticket["status"] == "open" and ticket["order_id"] == "ORD-5001"
    # No ticket code on the agent's side: the whole turn (with the agent's
    # reply) goes to Memoryx, which keeps what was done as a commitment.
    captured = [body for _, _, body, _ in server.calls("/memories") if "messages" in body]
    assert captured and captured[-1]["assistant"] is True
    assert captured[-1]["messages"][-1] == {"role": "assistant", "content": "Escalated: ticket T2-X."}
    assert not server.memories.get("cus_1001"), "nothing written by hand"


def test_a_later_conversation_gets_the_open_commitment_from_memoryx(memoryx, server):
    first = ScriptedModel(tool_call("escalate", {"reason": "Lost parcel"}), AIMessage(content="Escalated."))
    ask(build_agent(memoryx, "cus_1002", first), "Escalate please.", "conversation-1")
    ticket_id = json.loads(first.prompts[1][-1].content)["id"]
    # What Memoryx extracted from that turn (the fake server has no model).
    server.memories["cus_1002"] = [f"Assistant escalated User's order to tier-2 support, ticket {ticket_id}"]
    second = ScriptedModel(tool_call("get_ticket_status", {"ticket_id": f"**{ticket_id}**"}), AIMessage(content="It is open."))
    turn = ask(build_agent(memoryx, "cus_1002", second), "Any news on my boots?", "conversation-2")
    assert ticket_id in turn.customer_memory and ticket_id in second.prompts[0][0].content
    assert json.loads(second.prompts[1][-1].content)[0]["status"] == "open"


def test_tickets_are_bound_to_the_customer(memoryx):
    first = ScriptedModel(tool_call("escalate", {"reason": "x"}), AIMessage(content="ok"))
    ask(build_agent(memoryx, "cus_1002", first), "escalate", "a")
    ticket_id = json.loads(first.prompts[1][-1].content)["id"]
    other = ScriptedModel(tool_call("get_ticket_status", {"ticket_id": ticket_id}), AIMessage(content="ok"))
    ask(build_agent(memoryx, "cus_1001", other), "status?", "b")
    assert json.loads(other.prompts[1][-1].content)["tickets"] == []


def test_open_commitments_from_memoryx_are_repeated_last(memoryx, server, monkeypatch):
    from support_agent.agent import open_commitments
    context = "(data)\n\n## Open commitments (done, promised or offered earlier)\n- ticket T2-9 for the boots\n\n## Memories\n- Email only."
    assert open_commitments(context) == "## Open commitments (done, promised or offered earlier)\n- ticket T2-9 for the boots"
    assert open_commitments("## Memories\n- x") == ""
    monkeypatch.setattr(memoryx, "customer_context", lambda question, user: context)
    model = ScriptedModel(AIMessage(content="Your ticket T2-9 is with tier-2."))
    ask(build_agent(memoryx, "cus_1002", model), "status for hiking boots", "c")
    last = model.prompts[0][-1]
    assert last.type == "system" and "T2-9" in last.content and "Email only" not in last.content


def test_every_memoryx_call_carries_the_conversation(memoryx, server):
    # Tools run in worker threads; the id must still reach Memoryx from them.
    model = ScriptedModel(tool_call("search_customer_memory", {"query": "boots"}), AIMessage(content="ok"))
    ask(build_agent(memoryx, "cus_1002", model), "Where are my boots?", "cus_1002:conv-42")
    memory_calls = [r for r in server.requests if "/sources/" not in r[1]]
    assert memory_calls
    for method, path, body, params in memory_calls:
        ids = body if body else params
        assert ids.get("conversationId") == "conv-42" and ids.get("sessionId") == "conv-42", (method, path)
