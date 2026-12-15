"""Load SOP Markdown files into the organisation brain.

    support-agent-feed-sops [folder]          (default: ./sops)

A full load, safe to re-run: unchanged SOPs are skipped, edited ones are
ingested again, and SOPs no longer in the folder are removed. Each file's
name (without .md) is its document id; put the SOP's code in its first line
(``# SOP-RET-01: Returns and refunds``) so answers can cite it.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from support_agent.config import Settings
from support_agent.memoryx import Memoryx

CONNECTOR, TABLE = "sops", "support"


def read_sops(folder: Path) -> list[dict[str, Any]]:
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("# ")), path.stem)
        updated = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        docs.append({"id": path.stem, "title": title, "content": text, "updatedAt": updated, "metadata": {"kind": "sop"}})
    return docs


def feed(memoryx: Memoryx, folder: Path) -> dict[str, Any]:
    docs = read_sops(folder)
    if not docs:
        raise SystemExit(f"No .md files in {folder}")
    run = uuid.uuid4().hex
    sent = memoryx.sync_documents(CONNECTOR, TABLE, docs, run)
    removed = memoryx.sync_finish(CONNECTOR, TABLE, run)
    return {"sops": len(docs), "sent": sent.get("summary"), "removed": removed.get("summary", removed)}


def main() -> None:
    settings = Settings.from_env()
    settings.require("feeder_key")
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "sops")
    result = feed(Memoryx(settings.memoryx_url, settings.feeder_key, settings.project), folder)
    print(f"Sent {result['sops']} SOPs: {result['sent']}; removed: {result['removed']}")
    print("Memoryx indexes them in the background (a few minutes on a busy server).")


if __name__ == "__main__":
    main()
