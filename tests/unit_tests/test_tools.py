import json
from typing import Any, Dict, List
from unittest import mock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from maxaeo import InsufficientCreditsError, MaxAEO

from langchain_maxaeo import MaxAEOAsk, MaxAEOBrandMentions, MaxAEORetriever
from tests.unit_tests.fakes import FakeClient, answered


def tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": name, "args": args, "id": "call_1", "type": "tool_call"}


def test_client_built_from_key_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAXAEO_API_KEY", raising=False)
    monkeypatch.delenv("MAXAEO_BASE_URL", raising=False)
    tool = MaxAEOAsk(api_key="k_test", base_url="https://example.test/api/")
    assert isinstance(tool.client, MaxAEO)
    assert tool.client.api_key == "k_test"
    assert tool.client.base_url == "https://example.test/api"
    assert "k_test" not in repr(tool)  # key stays secret


def test_default_base_url_is_global(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAXAEO_BASE_URL", raising=False)
    monkeypatch.delenv("MAXAEO_REGION", raising=False)
    tool = MaxAEOAsk(api_key="k_test")
    assert tool.client.base_url == "https://maxaeo.ai/geoapi/geodata/developer"


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAXAEO_API_KEY", raising=False)
    with pytest.raises(Exception, match="utm|maxaeo.ai/developers"):
        MaxAEOAsk()


def test_ask_returns_answer_sources_searches_and_artifact() -> None:
    client = FakeClient()
    tool = MaxAEOAsk(client=client, timeout=120)
    msg = tool.invoke(tool_call("maxaeo_ask", {"question": "best crm", "platform": "perplexity"}))
    assert isinstance(msg, ToolMessage)
    text = msg.content
    assert text.startswith("perplexity answered (task task_1, 3 credits):")
    assert "HubSpot is free to start." in text
    assert "1. HubSpot CRM review https://a.com/hubspot" in text
    assert "https://b.com" not in text  # not cited
    assert "2. No flag https://c.com" in text
    assert "Searches the AI ran: best crm; crm startup" in text
    assert msg.artifact["task_id"] == "task_1"
    assert client.calls == [("ask", "perplexity", "best crm", {"timeout": 120})]


def test_ask_uses_default_platform_and_source_limit() -> None:
    client = FakeClient()
    tool = MaxAEOAsk(client=client, default_platform="gemini", max_sources=1, cited_only=False)
    text = tool.invoke({"question": "best crm"})
    assert client.calls[0][1] == "gemini"
    assert "1. HubSpot CRM review" in text
    assert "... and 2 more" in text


def test_ask_reports_failed_task_without_raising() -> None:
    failed = {
        "task_id": "task_9",
        "platform": "grok",
        "status": "failed",
        "error_code": "crawl_failed",
        "error_message": json.dumps({"zh": "zh-text", "en": "The page did not load"}),
    }
    tool = MaxAEOAsk(client=FakeClient([failed]))
    text = tool.invoke({"question": "q", "platform": "grok"})
    assert "grok did not answer (task task_9 failed: The page did not load)" in text
    assert "No credits were charged" in text
    assert "zh-text" not in text


def test_ask_turns_api_errors_into_tool_exception() -> None:
    err = InsufficientCreditsError(1023, "zh-text", "Insufficient credits")
    tool = MaxAEOAsk(client=FakeClient(error=err))
    with pytest.raises(ToolException, match="Insufficient credits"):
        tool.invoke({"question": "q"})
    tool.handle_tool_error = True
    assert "Insufficient credits" in tool.invoke({"question": "q"})


def test_ask_timeout_tells_the_model_not_to_ask_again() -> None:
    tool = MaxAEOAsk(
        client=FakeClient(error=TimeoutError("task t1 still running after 900s")),
        handle_tool_error=True,
    )
    assert "still running" in tool.invoke({"question": "q"})


def test_ask_through_the_real_sdk_with_mocked_http() -> None:
    """Exercises maxaeo.MaxAEO.ask (submit + wait) with the HTTP layer mocked."""
    replies: List[Any] = [{"task_id": "task_1", "status": "queued"}, answered()]
    tool = MaxAEOAsk(api_key="k_test")
    with (
        mock.patch.object(MaxAEO, "_post", side_effect=lambda *a, **k: replies.pop(0)) as post,
        mock.patch("maxaeo.client.time.sleep"),
    ):
        text = tool.invoke({"question": "best crm"})
    assert "HubSpot is free to start." in text
    paths = [c.args[0] for c in post.call_args_list]
    assert paths == ["/task/submit", "/task/get"]
    assert post.call_args_list[0].args[1] == {
        "platform": "chatgpt",
        "query": "best crm",
        "wait_seconds": 60,
    }


def test_brand_mentions_per_platform() -> None:
    client = FakeClient([answered(), answered(answer="Pipedrive only.")])
    tool = MaxAEOBrandMentions(client=client)
    msg = tool.invoke(
        tool_call(
            "maxaeo_brand_mentions",
            {
                "question": "best crm",
                "brands": ["HubSpot", "Salesforce", "Pipedrive", " "],
                "platforms": ["chatgpt", "perplexity"],
            },
        )
    )
    text = msg.content
    assert "- chatgpt: HubSpot #2 (in 1 source(s)), Salesforce #1, Pipedrive not mentioned" in text
    assert "- perplexity: HubSpot not mentioned, Salesforce not mentioned, Pipedrive #1" in text
    assert "order of first appearance among these names" in text
    assert client.calls[0][:3] == ("ask_many", ["chatgpt", "perplexity"], "best crm")
    rows = msg.artifact
    assert [r["platform"] for r in rows] == ["chatgpt", "perplexity"]
    assert rows[0]["mentions"]["HubSpot"] == {
        "mentioned": True,
        "rank": 2,
        "sources": ["https://a.com/hubspot"],
    }


def test_brand_mentions_default_platforms_and_failures() -> None:
    failed = {"task_id": "t2", "platform": "x", "status": "canceled", "error_code": "canceled"}
    client = FakeClient([failed])
    tool = MaxAEOBrandMentions(client=client, default_platforms=["copilot"])
    text = tool.invoke({"question": "q", "brands": ["Acme"]})
    assert client.calls[0][1] == ["copilot"]
    assert "copilot did not answer (task t2 canceled: canceled)" in text


def test_brand_mentions_needs_a_brand() -> None:
    tool = MaxAEOBrandMentions(client=FakeClient())
    with pytest.raises(ToolException, match="at least one brand"):
        tool.invoke({"question": "q", "brands": ["  "]})


def test_tool_schemas_are_model_friendly() -> None:
    ask = convert_to_openai_tool(MaxAEOAsk(client=FakeClient()))["function"]
    assert ask["name"] == "maxaeo_ask"
    assert ask["parameters"]["required"] == ["question"]
    assert "google-ai-mode" in ask["parameters"]["properties"]["platform"]["description"]
    mentions = convert_to_openai_tool(MaxAEOBrandMentions(client=FakeClient()))["function"]
    assert sorted(mentions["parameters"]["required"]) == ["brands", "question"]


def test_retriever_returns_cited_pages_as_documents() -> None:
    client = FakeClient()
    retriever = MaxAEORetriever(client=client, platform="perplexity", k=5)
    docs = retriever.invoke("best crm")
    assert [d.metadata["url"] for d in docs] == ["https://a.com/hubspot", "https://c.com"]
    assert docs[0].page_content == "HubSpot is a free CRM"
    assert docs[1].page_content == "No flag"
    assert docs[0].metadata["platform"] == "perplexity"
    assert docs[0].metadata["position"] == 1
    assert docs[0].metadata["query"] == "best crm"
    assert client.calls[0][1] == "perplexity"


def test_retriever_k_from_constructor_and_invoke() -> None:
    assert len(MaxAEORetriever(client=FakeClient(), k=1).invoke("q")) == 1
    retriever = MaxAEORetriever(client=FakeClient(), cited_only=False)
    assert len(retriever.invoke("q", k=2)) == 2


async def test_retriever_async() -> None:
    docs = await MaxAEORetriever(client=FakeClient()).ainvoke("q")
    assert len(docs) == 2


def test_retriever_raises_when_platform_did_not_answer() -> None:
    failed = {"task_id": "t3", "platform": "gemini", "status": "failed", "error_code": "timeout"}
    with pytest.raises(RuntimeError, match="gemini did not answer"):
        MaxAEORetriever(client=FakeClient([failed]), platform="gemini").invoke("q")
