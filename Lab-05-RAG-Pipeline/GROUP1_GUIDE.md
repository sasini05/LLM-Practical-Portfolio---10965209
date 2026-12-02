# Group 1 — Hybrid Retrieval and Reranking

This project compares five retrieval pipelines on the university handbook:

| Mode | What it does |
|---|---|
| `vector` | Basic RAG: Chroma vector search only |
| `vector_rerank` | Vector search + cross-encoder rerank (your previous pipeline) |
| `bm25` | Keyword search only |
| `hybrid` | Vector + BM25 merged with Reciprocal Rank Fusion (RRF) |
| `hybrid_rerank` | Hybrid retrieval + cross-encoder rerank (best/default) |

## Files

| File | Purpose |
|---|---|
| `hybrid_retrieval.py` | BM25 index, vector search, RRF fusion, reranker, all five modes |
| `rag_pipeline.py` | Builds context from retrieved chunks and generates the answer |
| `app.py` | Streamlit UI with a retrieval-mode selector and latency display |
| `eval/evaluate.py` | Runs all modes over the question set and prints metrics |
| `eval/questions.json` | 25 questions with gold pages and answer keywords |
| `requirements.txt` | Includes `rank-bm25==0.2.2` |

## How to run

```powershell
cd "D:\RAG Architecture"

# Activate the project environment
.\rag_env\Scripts\Activate.ps1

# One-time dependency (already installed)
pip install rank-bm25

# Run the app
streamlit run app.py
```

Use the **Pipeline** selector in the sidebar:

- Keep **Hybrid + Rerank** for normal use.
- Switch modes while demoing to show the ablation.

## How to run the evaluation

```powershell
# Quick smoke test: 5 questions, 2 modes
python eval\evaluate.py --limit 5 --modes vector hybrid_rerank

# Full comparison: 25 questions, all 5 modes
python eval\evaluate.py
```

The full run performs 125 generations, so it can take 20–40 minutes on
`llama3.2:3b`. Results are saved to `eval/results.json` with every answer,
retrieved pages, and timing.

Useful options:

```powershell
python eval\evaluate.py --limit 10
python eval\evaluate.py --modes vector bm25 hybrid hybrid_rerank
python eval\evaluate.py --top-k 5 --answer-k 3
```

## How it works

### 1. BM25 index (`hybrid_retrieval.py`)

Every chunk already stored in Chroma is loaded once and tokenized:

```python
chunks = vectorstore.get(include=["documents", "metadatas"])
corpus = [tokenize(chunk.text) for chunk in chunks]
bm25 = BM25Okapi(corpus)
```

The index is cached and rebuilt automatically when the Chroma count changes
(after uploading a new PDF).

Tokenization is important:

- Lowercases text.
- Keeps module codes such as `cs201.3` and `se305.6` together.
- Removes stopwords. Without this, a question word like `what` can appear in
  only one chunk and dominate the BM25 score.

### 2. Vector retrieval

Uses the existing `qwen3-embedding:0.6b` Chroma collection and retrieves the
top 20 chunks.

### 3. Reciprocal Rank Fusion (RRF)

BM25 and vector search produce two ranked lists. RRF merges them using only
their ranks, so their scores never need to be normalized:

```python
score = sum(1 / (60 + rank) for each list)
```

A chunk ranked highly by both retrievers wins. A chunk found by only one
retriever still contributes. `hybrid_retrieval.py` also deduplicates chunks
by text hash before fusing.

### 4. Cross-encoder reranking

The fused top 20 chunks are scored against the question with
`cross-encoder/ms-marco-MiniLM-L-6-v2`. The top 3 are passed to the LLM.
This is the `hybrid_rerank` mode and is the default in the app.

### 5. Generation (`rag_pipeline.py`)

`generate_answer()` builds numbered context blocks (`[Source 1]`, ...) with
document name and page, then sends them to `llama3.2:3b` with the existing
grounded-answer prompt. Sources are returned separately for the UI.

## Metrics

- **Recall@5** — fraction of questions where at least one gold page appears
  in the top 5 retrieved chunks.
- **MRR** — mean of `1 / rank` of the first relevant chunk. No relevant chunk
  gives 0.
- **Correctness** — keyword check against the generated answer. Every synonym
  group in `keywords` must match. This is deterministic but approximate, so
  spot-check `eval/results.json` manually for the report.
- **Latency** — retrieval and generation are timed separately, in milliseconds.

## Expected report table

| Mode | Recall@5 | MRR | Correctness | Retrieval ms | Generation ms | Total ms |
|---|---|---|---|---|---|---|
| vector | | | | | | |
| vector_rerank | | | | | | |
| bm25 | | | | | | |
| hybrid | | | | | | |
| hybrid_rerank | | | | | | |

Fill it from the output of `python eval\evaluate.py`.

## Troubleshooting

- **`No module named rank_bm25`** — run `pip install rank-bm25`.
- **Slow first question** — the reranker model and Ollama model load on first
  use; later questions are faster.
- **BM25 results look wrong** — delete the cached index by restarting the app;
  the index rebuilds from Chroma.
- **A stored PDF is not searchable** — click **Index stored PDFs** in the
  sidebar, or restart the app (it indexes `data/` automatically).
- **Ollama errors** — make sure `ollama serve` is running and both
  `llama3.2:3b` and `qwen3-embedding:0.6b` are installed.
