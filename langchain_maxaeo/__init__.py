"""LangChain integration for MaxAEO: ask ChatGPT, Perplexity, Gemini and other AI apps
through their real web apps, check brand mentions, and retrieve the pages they cite."""

from importlib import metadata

from langchain_maxaeo.retrievers import MaxAEORetriever
from langchain_maxaeo.tools import MaxAEOAsk, MaxAEOBrandMentions

try:
    __version__ = metadata.version(__package__ or "langchain_maxaeo")
except metadata.PackageNotFoundError:
    __version__ = ""

__all__ = ["MaxAEOAsk", "MaxAEOBrandMentions", "MaxAEORetriever", "__version__"]
