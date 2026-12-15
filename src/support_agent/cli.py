"""Chat with the support agent as a demo customer.

    support-agent --customer cus_1002 "My boots still haven't arrived. Where are they?"
    support-agent --customer cus_1002 --show-brains        # chat; prints what each brain gave
"""

from __future__ import annotations

import argparse
import uuid

from support_agent.agent import ask, build_agent
from support_agent.config import Settings
from support_agent.llm import chat_model
from support_agent.memoryx import Memoryx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message", nargs="*")
    parser.add_argument("--customer", default="cus_1001", help="the signed-in customer (demo: cus_1001 Priya, cus_1002 Daniel)")
    parser.add_argument("--show-brains", action="store_true", help="print the SOPs and customer memory the agent was given")
    parser.add_argument("--show-tools", action="store_true", help="print the tools the agent called")
    args = parser.parse_args()

    settings = Settings.from_env()
    settings.require("service_key")
    memoryx = Memoryx(settings.memoryx_url, settings.service_key, settings.project)
    graph = build_agent(memoryx, args.customer, chat_model(settings))
    thread = uuid.uuid4().hex

    def turn(text: str) -> None:
        result = ask(graph, text, thread)
        if args.show_brains:
            print(f"--- organisation brain (SOPs) ---\n{result.sops}\n--- customer brain ---\n{result.customer_memory}\n---")
        if args.show_tools:
            print(f"(tools: {', '.join(result.tools_called) or 'none'})")
        print(result.reply)

    if args.message:
        turn(" ".join(args.message))
        return
    while (text := input("customer> ").strip()) not in {"", "exit", "quit"}:
        turn(text)


if __name__ == "__main__":
    main()
