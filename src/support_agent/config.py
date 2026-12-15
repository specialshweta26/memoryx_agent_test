"""Settings from the environment (or a .env file in the working directory)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines into the environment; existing variables win."""
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    memoryx_url: str
    project: str
    service_key: str
    feeder_key: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        env = os.environ.get
        return cls(
            memoryx_url=env("MEMORYX_URL", "https://memoryx.onrender.com").rstrip("/"),
            project=env("MEMORYX_PROJECT", "current"),
            service_key=env("MEMORYX_SERVICE_KEY", ""),
            feeder_key=env("MEMORYX_FEEDER_KEY", ""),
            llm_base_url=env("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_api_key=env("LLM_API_KEY", ""),
            llm_model=env("LLM_MODEL", "gpt-4o-mini"),
        )

    def require(self, *names: str) -> None:
        missing = [n for n in names if not getattr(self, n)]
        if missing:
            env_names = {"service_key": "MEMORYX_SERVICE_KEY", "feeder_key": "MEMORYX_FEEDER_KEY", "llm_api_key": "LLM_API_KEY"}
            raise SystemExit("Missing settings: " + ", ".join(env_names.get(n, n) for n in missing) + " (see .env.example)")
