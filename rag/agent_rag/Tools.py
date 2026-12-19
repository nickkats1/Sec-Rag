import os
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, PrivateAttr, Field
from tavily import TavilyClient


from rag.retrievers.dense import DenseRetriever

### --- Search Tool --- ###

class Search(BaseModel):
    name: ClassVar[str] = "web_search"
    description: ClassVar[str] = "Search the web using Tavily."
    inputs: ClassVar[dict[str, Any]] = {
        "query": {"type": "string", "description": "The search query."}
    }

    tavily_api_key: str | None = Field(default=None, repr=False)
    max_results: int = Field(default=5, ge=1, le=20)

    def run(self, query: str) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        api_key = self.tavily_api_key or os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("Set TAVILY_API_KEY or pass tavily_api_key.")

        response = TavilyClient(api_key=api_key).search(
            query=query,
            max_results=self.max_results,
        )
        return [
            {
                "title": row["title"],
                "url": row["url"],
                "content": row["content"],
                "source": "tavily",
                "score": row["score"],
            }
            for row in response["results"]
        ]


### --- Retriever Tool --- ###


class RetrieverTool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: ClassVar[str] = "retriever"
    description: ClassVar[str] = "A dense retriever over SEC 10-K filings."
    inputs: ClassVar[dict[str, Any]] = {
        "query": {
            "type": "string",
            "description": "The query to retrieve relevant SEC 10-K chunks for.",
        }
    }

    chunks: list[Any]
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    default_top_k: int = 6

    _retriever: DenseRetriever = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._retriever = DenseRetriever(model_name=self.embedding_model)
        self._retriever.add_documents(self.chunks)

    def run(self, query: str, top_k: int | None = None) -> list[Any]:
        k = self.default_top_k if top_k is None else top_k
        return self._retriever.retrieve(query=query, top_k=k)
    