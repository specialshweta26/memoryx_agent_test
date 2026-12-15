"""The demo company systems and the SOP loader."""

from __future__ import annotations

from pathlib import Path

from support_agent.backend import Backend
from support_agent.feed_sops import read_sops

SOPS = Path(__file__).resolve().parents[1] / "sops"


def test_lookups_are_bound_to_the_customer():
    assert Backend("cus_1001").order("ORD-5003") == {"error": "No order ORD-5003 on this customer's account"}
    assert Backend("cus_1002").order("ord-5003")["id"] == "ORD-5003"
    assert Backend("cus_1001").returns() == []


def test_day_counts_for_sop_thresholds():
    order = Backend("cus_1002").order("ORD-5003")
    assert order["days_since_last_scan"] == 8
    assert order["days_past_promised_date"] == 9
    assert Backend("cus_1002").returns()[0]["days_since_label_scan"] == 12


def test_sops_have_ids_and_codes():
    docs = read_sops(SOPS)
    assert [d["id"] for d in docs] == ["escalation", "identity-and-tone", "order-delays", "returns-and-refunds"]
    assert all(d["title"].startswith("SOP-") for d in docs)
