"""Check the settings before running the agent: keys, permissions, project, SOPs.

    support-agent-check
"""

from __future__ import annotations

import httpx

from support_agent.config import Settings
from support_agent.memoryx import Memoryx, MemoryxError


def check(settings: Settings) -> list[tuple[bool, str]]:
    results: list[tuple[bool, str]] = []

    def me(key: str) -> dict:
        response = httpx.get(f"{settings.memoryx_url}/api/v1/auth/me", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        return response.json() if response.status_code == 200 else {"error": f"HTTP {response.status_code}"}

    try:
        health = httpx.get(f"{settings.memoryx_url}/api/v1/health", timeout=30).json()
        results.append((bool(health.get("ok")), f"server {settings.memoryx_url} answers ({health.get('server')} {health.get('version')})"))
    except httpx.HTTPError as err:
        return [(False, f"server {settings.memoryx_url} unreachable: {err}")]

    for name, key, kind, needs in (
        ("service key", settings.service_key, "service", {"memory:read", "memory:write", "knowledge:read"}),
        ("feeder key", settings.feeder_key, None, {"knowledge:write"}),
    ):
        if not key:
            results.append((False, f"{name}: not set"))
            continue
        info = me(key)
        grant = info.get("key") or {}
        if "error" in info:
            results.append((False, f"{name}: {info['error']} (wrong, revoked or expired)"))
            continue
        scopes = grant.get("scopes")
        has = set(scopes) if scopes else {"memory:read", "memory:write", "knowledge:read", "knowledge:write"}
        ok_kind = kind is None or grant.get("kind") == kind
        missing = needs - has
        results.append((ok_kind and not missing, f"{name}: kind {grant.get('kind')}, scopes {', '.join(sorted(has))}"
                        + (f"; needs kind {kind}" if not ok_kind else "") + (f"; missing {', '.join(sorted(missing))}" if missing else "")))

    if settings.service_key:
        memoryx = Memoryx(settings.memoryx_url, settings.service_key, settings.project)
        ids = [p.get("id") for p in memoryx.projects()]
        visible = settings.project == "current" or settings.project in ids
        results.append((visible, f"project {settings.project}: {'visible to the service key' if visible else 'NOT visible to the service key'}"))
        if visible:
            try:
                hits = memoryx.search_sops("refund return escalation late order")
                results.append((bool(hits), f"SOPs searchable: {len(hits)} passage(s)" if hits else "SOPs not found yet: run support-agent-feed-sops and wait for indexing"))
            except MemoryxError as err:
                results.append((False, f"SOP search failed: {err}"))
    return results


def main() -> None:
    results = check(Settings.from_env())
    for ok, line in results:
        print(("OK   " if ok else "FAIL ") + line)
    raise SystemExit(0 if all(ok for ok, _ in results) else 1)


if __name__ == "__main__":
    main()
