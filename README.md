# SEC RAG

This repo consists of Retrieval Augmented Generation (RAG) on SEC-10K Filings.

## About

This repo consists of RAG on SEC10-K Filings for Google that came out in late 2026. This is nothing against Google and I am not a financial advisor. RAG is usually not scored. All retrievers are scored as well as the evaluations using LLM-as-a-judge with a stronger model. 

## Types of RAG in this code base:

- **Dense (faiss retriever)**: `bge-small-en-v1.5` embeddings in a FAISS index. Notebook: [dense.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/dense.ipynb)
- **Sparse(BM25 Retriever)**: Keyword ranking with `bm25s`. Notebook: [bm25.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/bm25.ipynb)
- **Hybrid(BM25 + Dense)**: Weighted reciprocal rank fusion, 0.4 BM25 and 0.6 dense. Notebook: [hybrid.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid.ipynb)
- **Cross-Encoder + HyBrid**: Hybrid pulls 30 candidates and `ms-marco-MiniLM-L-6-v2` reranks them. Notebook: [hybrid-cross-encoder.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid-cross-encoder.ipynb)
- **Agentic RAG (Dense Retriever + tavily search)**: Searches, grades, rewrites the query and goes to the web if it has to. Notebook: [agentic-rag.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/agentic-rag.ipynb)
- **HyDE**: Drafts a made-up passage and searches with that instead of the question. Notebook: [hyde-metrics.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hyde-metrics.ipynb)

**Note:** I do not include the actual SEC-File in this codebase. You will need to go to Sec-Edgar to get them.

## Results

20 gold questions, one 10-K (107 pages), top 6 chunks. Every number comes from the notebooks, and each name below links to its notebook. Retrieval and generation are scored separately, so a bad answer can be traced to the search or to the model.

### Did it find the right pages?

| Retriever | Recall@6 | MRR | nDCG@6 | Macro F1@6 |
| --- | ---: | ---: | ---: | ---: |
| [BM25](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/bm25.ipynb) † | 0.789 | 0.772 | 0.821 | - |
| [Dense](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/dense.ipynb) | 0.764 | 0.900 | 0.893 | 0.442 |
| [HyDE](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hyde-metrics.ipynb) | 0.739 | 0.808 | 0.813 | 0.417 |
| [Hybrid](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid.ipynb) | 0.868 | 0.908 | 0.898 | 0.499 |
| [**Hybrid + Cross-Encoder**](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid-cross-encoder.ipynb) | **0.881** | **0.942** | **0.937** | 0.542 |
| [Agentic](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/agentic-rag.ipynb) | 0.747 | 0.925 | 0.921 | **0.558** |

### Did it answer from those pages?

| Retriever | Faithfulness | Relevance | Hallucination rate | "I do not know" |
| --- | ---: | ---: | ---: | ---: |
| [BM25](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/bm25.ipynb) † | **0.944** | 0.844 | **0.056** | 2 |
| [Dense](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/dense.ipynb) | 0.714 | 0.911 | 0.333 | 2 |
| [HyDE](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hyde-metrics.ipynb) | 0.778 | **0.939** | 0.222 | 2 |
| [Hybrid](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid.ipynb) | 0.842 | 0.884 | 0.158 | 1 |
| [Hybrid + Cross-Encoder](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/hybrid-cross-encoder.ipynb) | 0.842 | 0.900 | 0.158 | 1 |
| [Agentic](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/agentic-rag.ipynb) | 0.942 | 0.872 | 0.100 | 0 |

† BM25 is from an earlier run with 688 chunks and 8 chunks of context. The other rows use 679 chunks, and the fixed retrievers use 6 chunks of context.

The judge scores move a little between runs. Dense was run again in the HyDE notebook and got 0.722 faithfulness, 0.867 relevance and a 0.278 hallucination rate.

### What the scores say

- **The cross-encoder finds the most.** It has the best recall, MRR and nDCG of everything here.
- **HyDE did not beat plain dense at finding pages.** It scored lower on all four retrieval metrics.
- **Relevant is not the same as faithful.** HyDE and dense have the two highest relevance scores and also the two highest hallucination rates.
- **Only the agent answered the calculation question.** The gold answer for Google Cloud's operating margin is worked out from two numbers. The fixed pipelines are told not to calculate, so they all said "I do not know." The agent said 23.7%, which is right.
- **A judge can miss a wrong answer.** The judge never sees the gold answer. The agent said Larry Page and Sergey Brin hold 89.3% of the voting power. That is their share of the Class B stock. The voting power is 52.7%. This is why the notebooks print the gold answer next to every prediction.

## The Agent

The agent loop is plain Python, with no agent framework. It always starts with the filing. The cross-encoder drops passages that do not match the question. Web search is only offered when the filing is not enough, and the loop stops after 3 steps. On the gold set it averaged 1.5 searches per question and used the web on 5 of 20.

![Agentic RAG calling the retriever and web search tools](assets/images/agentic-rag.png)

Alphabet's number came from the 10-K and Microsoft's came from the web. The full run is in [agentic-rag.ipynb](https://github.com/nickkats1/Sec-Rag/blob/main/notebooks/agentic-rag.ipynb).

## Getting Started

First, you must have the following API Keys

```bash
OPENAI_API_KEY = "your api key here"
TAVILY_API_KEY = "your tavily api key here"
HF_TOKEN = "your hf token here"
```
```bash
git clone https://github.com/nickkats1/Sec-Rag
cd Sec-Rag
pip install -r requirements.txt
```

Put the 10-K PDF at `data/google_10K.pdf`. The `data/` folder is gitignored. Use Python 3.14 to run the code locally. The notebooks run on a Colab GPU, with the keys in Colab Secrets.

### Try a retriever

BM25 does not need a GPU or any API keys:

```python
from rag.utils import load_documents, chunk
from rag.retrievers.bm25_retriever import BM25Retriever

documents = load_documents("data/google_10K.pdf")
chunks = chunk(documents, chunk_size=600, chunk_overlap=60)

retriever = BM25Retriever()
retriever.add_documents(chunks)

for doc in retriever.retrieve("Which board committee oversees cybersecurity risk?", top_k=3):
    print(doc.metadata["page"], doc.page_content[:200])
```

`DenseRetriever` and `HybridRetriever` have the same `add_documents` and `retrieve`, so they can be swapped right in.

## The Gold Set

`gold.json` has 20 questions: 13 lookups, 4 explanations, 2 comparisons and 1 calculation. Each one has the answer, the pages it is on and the quote that proves it:

```json
{
  "id": "q2",
  "question": "How many people did Alphabet employ at the end of 2025?",
  "answer": "190,820 employees",
  "pages": [7, 39],
  "type": "lookup",
  "evidence": [
    {"page": 39, "quote": "• As of December 31, 2025, we had 190,820 employees."}
  ]
}
```

## File Layout
```text
Sec-Rag/
├── assets/
│   └── images/        # README images
├── rag/
│   ├── agent_rag/     # Agentic RAG loop & tools
│   ├── metrics/       # Retrieval & generation evaluation metrics
│   ├── retrievers/    # BM25, Dense, Hybrid, Rerank
│   ├── config.py
│   ├── model_utils.py
│   └── utils.py
├── notebooks/         # Experiment & evaluation notebooks
├── tests/
└── gold.json          # Golden QA evaluation set
```

## License

[MIT](/home/nick/github-projects/Sec-Rag/LICENSE)