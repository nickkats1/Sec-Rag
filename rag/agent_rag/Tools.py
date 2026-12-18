from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, PrivateAttr, Field

from rag.retrievers.dense import DenseRetriever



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
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    default_top_k: int = 6

    _retriever: DenseRetriever = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._retriever = DenseRetriever(model_name=self.embedding_model)
        self._retriever.add_documents(self.chunks)

    def run(self, query: str, top_k: int | None = None) -> list[Any]:
        k = self.default_top_k if top_k is None else top_k
        return self._retriever.retrieve(query=query, top_k=k)
    
    

class Search(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: ClassVar[str] = "web_search"
    description: ClassVar[str] = (
        "Searches the web for relevant information when local RAG context is insufficient."
    )
    inputs: ClassVar[dict[str, Any]] = {
        "query": {
            "type": "string",
            "description": (
                "The query to search on the web after attempting RAG retrieval."
            ),
        }
    }


    tavily_api_key: str | None = Field(default=None)
    max_results: int = 5

    def _search_tavily(self, query: str) -> list[dict[str, Any]]:
        from tavily import TavilyClient

        api_key = self.tavily_api_key
        if not api_key:
            raise ValueError("Missing Tavily API key. Set tavily_api_key or TAVILY_API_KEY.")

        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=self.max_results)
        return response.get("results", [])

    def _search_ddg(self, query: str) -> list[dict[str, Any]]:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=self.max_results))
        return [
            {
                "title": r.get("title"),
                "url": r.get("href"),
                "content": r.get("body"),
                "source": "duckduckgo",
            }
            for r in results
        ]

    def run(self, query: str) -> list[dict[str, Any]]:
        try:
            rows = self._search_tavily(query)
            if rows:
                return [
                    {
                        "title": r.get("title"),
                        "url": r.get("url"),
                        "content": r.get("content"),
                        "score": r.get("score"),
                        "source": "tavily",
                    }
                    for r in rows
                ]
        except Exception:
            pass

        return self._search_ddg(query)





def tool_schema(tool: Any) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": tool.inputs,
                "required": list(tool.inputs),
            },
        },
    }
