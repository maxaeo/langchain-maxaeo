"""Shared client settings and formatting helpers."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from langchain_core.utils import secret_from_env
from maxaeo import MaxAEO
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

PLATFORMS = (
    "chatgpt",
    "perplexity",
    "gemini",
    "claude",
    "copilot",
    "grok",
    "google-ai-mode",
    "google-ai-overview",
)
SIGNUP_URL = "https://maxaeo.ai/developers/?utm_source=langchain&utm_medium=integration"


class MaxAEOClientMixin(BaseModel):
    """API key, base URL and wait time shared by the MaxAEO tools and retriever."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("MAXAEO_API_KEY", default=None)
    )
    """MaxAEO API key. Defaults to the `MAXAEO_API_KEY` environment variable."""

    base_url: Optional[str] = None
    """API base URL. Defaults to https://maxaeo.ai/geoapi/geodata/developer."""

    timeout: float = 900
    """Seconds to wait for an answer before giving up (the task keeps running)."""

    client: Any = Field(default=None, exclude=True)
    """A ready `maxaeo.MaxAEO` client. Built from `api_key` and `base_url` if not given."""

    @model_validator(mode="after")
    def _build_client(self) -> MaxAEOClientMixin:
        if self.client is None:
            key = self.api_key.get_secret_value() if self.api_key else None
            self.client = MaxAEO(key, base_url=self.base_url)
        return self


def english(msg: Any) -> str:
    """Error messages may be a JSON string {"zh": ..., "en": ...}; keep the English text."""
    if isinstance(msg, dict):
        return str(msg.get("en") or msg.get("zh") or "")
    text = str(msg or "")
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(parsed, dict):
        return str(parsed.get("en") or parsed.get("zh") or text)
    return text


def failure_text(task: Dict[str, Any]) -> str:
    """One line explaining why a task has no answer."""
    status = task.get("status")
    task_id = task.get("task_id", "")
    platform = task.get("platform", "")
    if status in ("failed", "canceled"):
        reason = english(task.get("error_message")) or task.get("error_code") or "no reason given"
        return (
            f"{platform} did not answer (task {task_id} {status}: {reason}). "
            "No credits were charged. Try again later or use another platform."
        )
    return (
        f"{platform} task {task_id} is still {status}. It keeps running and is charged only if "
        "it succeeds: read it later by task ID instead of asking again."
    )


def citations(task: Dict[str, Any], cited_only: bool = True) -> List[Dict[str, Any]]:
    return MaxAEO.sources(task, cited_only=cited_only)
