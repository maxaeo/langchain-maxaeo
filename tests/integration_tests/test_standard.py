"""LangChain standard integration tests. They call the real MaxAEO API and SPEND CREDITS
(about 3 credits per task, roughly 10 tasks per full run). Skipped unless MAXAEO_API_KEY is set:

    MAXAEO_API_KEY=... uv run --group test pytest tests/integration_tests/
"""

import os
from typing import Any, Dict, Type

import pytest

pytest.importorskip("langchain_tests")  # langchain-tests needs Python >= 3.11

from langchain_tests.integration_tests import RetrieversIntegrationTests, ToolsIntegrationTests  # noqa: E402

from langchain_maxaeo import MaxAEOAsk, MaxAEORetriever

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("MAXAEO_API_KEY"), reason="MAXAEO_API_KEY not set"),
]


class TestMaxAEOAskIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[MaxAEOAsk]:
        return MaxAEOAsk

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"default_platform": "perplexity"}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"question": "What is generative engine optimization?"}


class TestMaxAEORetrieverIntegration(RetrieversIntegrationTests):
    @property
    def retriever_constructor(self) -> Type[MaxAEORetriever]:
        return MaxAEORetriever

    @property
    def retriever_constructor_params(self) -> Dict[str, Any]:
        return {"platform": "perplexity"}

    @property
    def retriever_query_example(self) -> str:
        return "best CRM for a 10-person startup"
