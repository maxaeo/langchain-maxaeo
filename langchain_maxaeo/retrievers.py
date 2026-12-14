"""MaxAEO retriever: the pages an AI app cites for a question, as Documents."""

from __future__ import annotations

from typing import List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from langchain_maxaeo._client import MaxAEOClientMixin, citations, failure_text


class MaxAEORetriever(MaxAEOClientMixin, BaseRetriever):  # type: ignore[misc]
    """Ask an AI app a question and return the pages it cites as Documents.

    `page_content` is the snippet the app showed (or the page title if there is
    none). Metadata has `url`, `title`, `domain`, `cited`, `position`, `platform`,
    `task_id` and `query`. Every call is a new paid task.

    Instantiate:
        ```python
        from langchain_maxaeo import MaxAEORetriever

        retriever = MaxAEORetriever(platform="perplexity", k=5)
        ```

    Invoke:
        ```python
        docs = retriever.invoke("best CRM for a 10-person startup")
        ```
    """

    platform: str = "chatgpt"
    """Platform ID to ask."""

    k: int = 10
    """Maximum number of documents to return."""

    cited_only: bool = True
    """Only return pages the answer cites (platforms that don't say keep all pages)."""

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        k: Optional[int] = None,
    ) -> List[Document]:
        task = self.client.ask(self.platform, query, timeout=self.timeout)
        if task.get("status") != "succeeded":
            raise RuntimeError(failure_text(task))
        docs = []
        for i, src in enumerate(citations(task, self.cited_only), 1):
            docs.append(
                Document(
                    page_content=src.get("snippet") or src.get("title") or src.get("url") or "",
                    metadata={
                        "url": src.get("url"),
                        "title": src.get("title"),
                        "domain": src.get("domain"),
                        "cited": src.get("cited"),
                        "position": src.get("rank") or i,
                        "platform": task.get("platform") or self.platform,
                        "task_id": task.get("task_id"),
                        "query": query,
                    },
                )
            )
        return docs[: k if k is not None else self.k]
