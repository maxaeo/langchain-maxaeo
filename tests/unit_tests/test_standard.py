"""LangChain standard unit tests (langchain-tests) for the tools."""

from typing import Any, Dict, Tuple, Type

import pytest

pytest.importorskip("langchain_tests")  # langchain-tests needs Python >= 3.11

from langchain_tests.unit_tests import ToolsUnitTests  # noqa: E402

from langchain_maxaeo import MaxAEOAsk, MaxAEOBrandMentions


class TestMaxAEOAskStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[MaxAEOAsk]:
        return MaxAEOAsk

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"api_key": "k_test"}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"question": "best CRM for a 10-person startup", "platform": "perplexity"}

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return {"MAXAEO_API_KEY": "k_env"}, {}, {"api_key": "k_env"}


class TestMaxAEOBrandMentionsStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[MaxAEOBrandMentions]:
        return MaxAEOBrandMentions

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"api_key": "k_test"}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {
            "question": "best CRM for a 10-person startup",
            "brands": ["HubSpot", "Pipedrive"],
            "platforms": ["chatgpt", "gemini"],
        }

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return {"MAXAEO_API_KEY": "k_env"}, {}, {"api_key": "k_env"}
