"""A stand-in for maxaeo.MaxAEO so unit tests never touch the network or spend credits."""

from typing import Any, Dict, List

TERMINAL = ("succeeded", "failed", "canceled")


def answered(
    platform: str = "chatgpt", answer: str = "", task_id: str = "task_1"
) -> Dict[str, Any]:
    return {
        "task_id": task_id,
        "platform": platform,
        "query": "best crm",
        "status": "succeeded",
        "credits": 3,
        "share_link": "https://example.com/share/1",
        "answer": answer or "Try Salesforce or HubSpot. HubSpot is free to start.",
        "raw_result": {
            "references": [
                {
                    "rank": 1,
                    "title": "HubSpot CRM review",
                    "url": "https://a.com/hubspot",
                    "domain": "a.com",
                    "cited": True,
                    "snippet": "HubSpot is a free CRM",
                },
                {"rank": 2, "title": "Other", "url": "https://b.com", "cited": False},
                {"rank": 3, "title": "No flag", "url": "https://c.com"},
            ],
            "agentSteps": [
                {"type": "search", "queries": ["best crm", "crm startup"]},
                {"type": "search", "queries": ["best crm"]},
            ],
        },
    }


class FakeClient:
    def __init__(self, tasks: List[Dict[str, Any]] | None = None, error: Exception | None = None):
        self.tasks = list(tasks or [answered()])
        self.error = error
        self.calls: List[tuple] = []

    def ask(self, platform: str, query: str, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(("ask", platform, query, kwargs))
        if self.error:
            raise self.error
        return {**self.tasks.pop(0), "platform": platform}

    def ask_many(self, platforms: List[str], queries: str, **kwargs: Any) -> List[Dict[str, Any]]:
        self.calls.append(("ask_many", list(platforms), queries, kwargs))
        if self.error:
            raise self.error
        return [{**self.tasks.pop(0), "platform": p} for p in platforms]
