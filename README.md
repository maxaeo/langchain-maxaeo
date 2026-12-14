# langchain-maxaeo

LangChain tools and a retriever for [MaxAEO](https://maxaeo.ai/ai-visibility-api/?utm_source=langchain&utm_medium=integration). It asks **ChatGPT, Perplexity, Gemini, Claude, Grok, Copilot, Google AI Mode and Google AI Overviews** a question **through their real web apps** and returns what a user sees there: the answer, the pages it cites and the web searches the AI ran.

The official model APIs don't return any of this. Use it to:

- give an agent **real AI-search answers** to research a market, a product or a brand;
- **measure AI visibility**: does ChatGPT or Perplexity mention your brand, before or after your competitors?
- **find the pages AI cites** for a topic, as LangChain `Document`s for RAG or analysis.

Pay per answer, no subscription. New accounts get **100 free credits**. Most platforms cost 3 credits per answer, and failed or canceled tasks are free. [Get an API key](https://maxaeo.ai/developers/?utm_source=langchain&utm_medium=integration).

## Installation

```bash
pip install -U langchain-maxaeo
export MAXAEO_API_KEY="your-key"
```

This installs [`maxaeo`](https://pypi.org/project/maxaeo/), the official MaxAEO Python SDK, and `langchain-core`.

## Components

| Class | Type | What it does |
|---|---|---|
| `MaxAEOAsk` | Tool | Ask one platform a question. Returns the answer, cited sources and the searches the AI ran. |
| `MaxAEOBrandMentions` | Tool | Ask one or more platforms a question and check which of the given brand names each answer mentions, in what order, and which cited pages mention them. |
| `MaxAEORetriever` | Retriever | Ask a platform and return the pages it cites as `Document`s. |

All three take `api_key` (default: `MAXAEO_API_KEY`), `base_url` (default: `https://maxaeo.ai/geoapi/geodata/developer`), `timeout` (seconds to wait for an answer, default 900) and an optional ready-made `client` (`maxaeo.MaxAEO`).

Platform IDs: `chatgpt`, `perplexity`, `gemini`, `claude`, `copilot`, `grok`, `google-ai-mode`, `google-ai-overview`.

## Use the tools directly

```python
from langchain_maxaeo import MaxAEOAsk, MaxAEOBrandMentions

ask = MaxAEOAsk()
print(ask.invoke({"question": "best CRM for a 10-person startup", "platform": "perplexity"}))
# perplexity answered (task task_…, 3 credits):
#
# For a 10-person startup, HubSpot …
#
# Sources:
# 1. Best CRM software for small business https://…
# Searches the AI ran: best crm small business 2026; …

check = MaxAEOBrandMentions(default_platforms=["chatgpt", "perplexity", "google-ai-mode"])
print(
    check.invoke(
        {
            "question": "best CRM for a 10-person startup",
            "brands": ["YourBrand", "HubSpot", "Salesforce", "Pipedrive"],
        }
    )
)
# Brand mentions for "best CRM for a 10-person startup":
# - chatgpt: YourBrand not mentioned, HubSpot #1 (in 2 source(s)), Salesforce #2, Pipedrive #3
# - perplexity: …
```

`#N` (`rank` in the artifact) is the order of first appearance **among the names you gave**, not a position in the AI's full list.

Both tools use `response_format="content_and_artifact"`. Call them with a tool call to get the full task (answer, every source, credits, share link) as the `ToolMessage.artifact`:

```python
msg = ask.invoke(
    {
        "name": "maxaeo_ask",
        "args": {"question": "HubSpot alternatives"},
        "id": "1",
        "type": "tool_call",
    }
)
task = msg.artifact
print(task["task_id"], task["credits"], task["share_link"])
```

## Use with an agent

```python
from langchain.agents import create_agent
from langchain_maxaeo import MaxAEOAsk, MaxAEOBrandMentions

tools = [
    MaxAEOAsk(handle_tool_error=True),
    MaxAEOBrandMentions(default_platforms=["chatgpt", "perplexity"], handle_tool_error=True),
]
agent = create_agent("openai:gpt-5-mini", tools)  # any chat model that supports tool calling

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Does ChatGPT or Perplexity recommend Pipedrive for small sales teams? "
                "Compare it with HubSpot and tell me which pages they cite.",
            }
        ]
    }
)
print(result["messages"][-1].content)
```

`handle_tool_error=True` passes problems (out of credits, a platform under maintenance, a timeout) back to the model as text instead of raising. Each tool call is a new paid task and takes 30 seconds to a few minutes, so keep the agent's step limit sensible.


## Retriever

```python
from langchain_maxaeo import MaxAEORetriever

retriever = MaxAEORetriever(platform="perplexity", k=5)
for doc in retriever.invoke("best CRM for a 10-person startup"):
    print(doc.metadata["position"], doc.metadata["url"], doc.page_content[:80])
```

`page_content` is the snippet the platform showed (or the title). Metadata: `url`, `title`, `domain`, `cited`, `position`, `platform`, `task_id`, `query`. Set `cited_only=False` to also get pages the platform showed without citing them. If the platform doesn't answer, the retriever raises `RuntimeError` (no credits are charged for that task).

## Billing and reliability

- Charged per successful answer only. Failed and canceled tasks are free. [Pricing](https://maxaeo.ai/developers/pricing?utm_source=langchain&utm_medium=integration).
- Submitting is protected against double charging by the `maxaeo` SDK: if the network drops or the API answers `ret=-1`, it looks the task up by question text before submitting again.
- If an answer is not ready within `timeout`, the tool raises with the task ID. The task keeps running on MaxAEO and is charged only if it succeeds; read it later with `maxaeo.MaxAEO().get(task_id)` rather than asking again.

## Development

```bash
uv sync --group test --group lint
uv run --group test pytest --disable-socket --allow-unix-socket tests/unit_tests/   # offline, no credits
uv run --group lint ruff check .
MAXAEO_API_KEY=... uv run --group test pytest tests/integration_tests/              # real API, spends ~30 credits
```

Unit tests include LangChain's standard `ToolsUnitTests`; integration tests run `ToolsIntegrationTests` and `RetrieversIntegrationTests`.

## Links

- [MaxAEO AI Visibility API](https://maxaeo.ai/ai-visibility-api/?utm_source=langchain&utm_medium=integration)
- [API docs](https://maxaeo.ai/docs/developers/?utm_source=langchain&utm_medium=integration)
- [Python SDK on PyPI](https://pypi.org/project/maxaeo/)
- Support: support@maxaeo.ai

## License

MIT
