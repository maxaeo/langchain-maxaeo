"""MaxAEO tools: ask real AI apps a question, and check which brands they mention."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from maxaeo import APIConnectionError, MaxAEO, MaxAEOError, mentions
from pydantic import BaseModel, Field

from langchain_maxaeo._client import (
    PLATFORMS,
    MaxAEOClientMixin,
    citations,
    failure_text,
)

_PLATFORM_HELP = (
    "Platform ID: " + ", ".join(PLATFORMS) + ". Leave empty for the tool's default platform."
)


def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a client call and turn API problems into ToolException."""
    try:
        return fn(*args, **kwargs)
    except (MaxAEOError, APIConnectionError, TimeoutError) as e:
        raise ToolException(f"MaxAEO: {e}") from e


class MaxAEOAskInput(BaseModel):
    """Input for MaxAEOAsk."""

    question: str = Field(
        description="The question to ask, written the way a real user would ask it."
    )
    platform: Optional[str] = Field(default=None, description=_PLATFORM_HELP)


class MaxAEOAsk(MaxAEOClientMixin, BaseTool):  # type: ignore[misc]
    """Ask ChatGPT, Perplexity, Gemini and other AI apps through their real web apps.

    Returns the answer the app shows users, the pages it cites and the web searches
    it ran. The full task (answer, all sources, credits, share link) is the tool
    message artifact.

    Setup:
        ```bash
        pip install -U langchain-maxaeo
        export MAXAEO_API_KEY="your-key"
        ```

    Instantiate:
        ```python
        from langchain_maxaeo import MaxAEOAsk

        tool = MaxAEOAsk(default_platform="perplexity")
        ```

    Invoke:
        ```python
        tool.invoke({"question": "best CRM for a 10-person startup", "platform": "chatgpt"})
        ```
    """

    name: str = "maxaeo_ask"
    description: str = (
        "Ask a real AI assistant or AI search app (ChatGPT, Perplexity, Gemini, Claude, "
        "Copilot, Grok, Google AI Mode, Google AI Overview) one question through its web app. "
        "Returns the answer real users see, the web pages it cites and the searches it ran. "
        "Use it to find out what AI search tells people about a topic, product or brand. "
        "Each call is a new paid task and takes 30 seconds to a few minutes."
    )
    args_schema: Type[BaseModel] = MaxAEOAskInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    default_platform: str = "chatgpt"
    """Platform used when the call does not name one."""

    cited_only: bool = True
    """Only list pages the answer cites (platforms that don't say keep all pages)."""

    max_sources: int = 10
    """How many sources to list in the text returned to the model."""

    def _run(
        self,
        question: str,
        platform: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        platform = (platform or self.default_platform).strip()
        task = _call(self.client.ask, platform, question, timeout=self.timeout)
        if task.get("status") != "succeeded":
            return failure_text(task), task
        lines = [
            f"{platform} answered (task {task.get('task_id')}, {task.get('credits', 0)} credits):",
            "",
            (task.get("answer") or "").strip() or "(empty answer)",
        ]
        sources = citations(task, self.cited_only)
        if sources:
            lines += ["", "Sources:"]
            for i, src in enumerate(sources[: self.max_sources], 1):
                label = src.get("title") or src.get("domain") or ""
                lines.append(f"{i}. {label} {src.get('url') or ''}".rstrip())
            if len(sources) > self.max_sources:
                lines.append(f"... and {len(sources) - self.max_sources} more")
        searches = MaxAEO.search_queries(task)
        if searches:
            lines += ["", "Searches the AI ran: " + "; ".join(searches)]
        return "\n".join(lines), task


class MaxAEOBrandMentionsInput(BaseModel):
    """Input for MaxAEOBrandMentions."""

    question: str = Field(description="The question to ask, written the way a buyer would ask it.")
    brands: List[str] = Field(
        description="Brand names to look for in the answer, e.g. your brand and competitors."
    )
    platforms: Optional[List[str]] = Field(
        default=None,
        description="Platform IDs to ask: "
        + ", ".join(PLATFORMS)
        + ". Leave empty for the tool's default platforms.",
    )


class MaxAEOBrandMentions(MaxAEOClientMixin, BaseTool):  # type: ignore[misc]
    """Ask AI apps a question and check which brand names their answers mention.

    For each platform it reports whether each brand is mentioned, its order of first
    appearance among the given names (`rank`, not a position in the AI's full list)
    and which shown pages mention it. The artifact holds one dict per platform.

    Instantiate:
        ```python
        from langchain_maxaeo import MaxAEOBrandMentions

        tool = MaxAEOBrandMentions(default_platforms=["chatgpt", "perplexity"])
        ```

    Invoke:
        ```python
        tool.invoke({"question": "best CRM for startups", "brands": ["HubSpot", "Pipedrive"]})
        ```
    """

    name: str = "maxaeo_brand_mentions"
    description: str = (
        "Ask real AI apps (ChatGPT, Perplexity, Gemini, Google AI Mode and others) a question "
        "and check which of the given brand names their answers mention, in what order, and "
        "which cited pages mention them. Use it to measure a brand's AI search visibility. "
        "Each platform asked is a new paid task; answers take 30 seconds to a few minutes."
    )
    args_schema: Type[BaseModel] = MaxAEOBrandMentionsInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    default_platforms: List[str] = Field(default_factory=lambda: ["chatgpt"])
    """Platforms used when the call does not name any."""

    def _run(
        self,
        question: str,
        brands: List[str],
        platforms: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        names = [b.strip() for b in brands if b and b.strip()]
        if not names:
            raise ToolException("Give at least one brand name.")
        targets = [p.strip() for p in (platforms or self.default_platforms) if p.strip()]
        tasks = _call(self.client.ask_many, targets, question, timeout=self.timeout)
        lines: List[str] = [f'Brand mentions for "{question}":']
        results: List[Dict[str, Any]] = []
        for task in tasks:
            platform = task.get("platform") or ""
            row: Dict[str, Any] = {
                "platform": platform,
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "credits": task.get("credits", 0),
                "share_link": task.get("share_link"),
                "mentions": None,
            }
            results.append(row)
            if task.get("status") != "succeeded":
                lines.append(f"- {failure_text(task)}")
                continue
            found = mentions(task, names)
            row["mentions"] = found
            parts = []
            for name, m in found.items():
                if m["mentioned"]:
                    part = f"{name} #{m['rank']}"
                    if m["sources"]:
                        part += f" (in {len(m['sources'])} source(s))"
                else:
                    part = f"{name} not mentioned"
                parts.append(part)
            lines.append(f"- {platform}: " + ", ".join(parts))
        lines.append("(#N is the order of first appearance among these names in the answer.)")
        return "\n".join(lines), results
