# Lab 05 — Retrieval-Augmented Generation (RAG) Pipeline

**Module:** PUSL 3205 — Large Language Models and Generative AI  
**Portfolio:** Large Language Models and Generative AI Practical Portfolio  
**Lab sheet:** `Lab sheet 5 (1).pdf` — *RAG Architecture*  
**Group activity:** Group 1 — *Hybrid Retrieval and Reranking*  
**Application:** University AI Assistant (NSBM Computing Awards Handbook)  
**Completion/documentation date:** 3 December 2026  
**Status:** Core RAG application and all five retrieval pipelines implemented; 25-question automated benchmark completed. Manual factual verification and broader multi-document benchmarking remain recommended improvements.

---

## 1. Laboratory Session

This laboratory involved building a document-grounded university question-answering assistant using Retrieval-Augmented Generation (RAG). The lecturer's lab sheet introduced the basic workflow: prepare a Python environment; install and run a local LLM and embedding model with Ollama; load and split PDFs; index document chunks in ChromaDB; retrieve relevant text; and present answers in a chat interface.

The lab also required extending the application to support **multiple PDFs and user-uploaded PDF documents**. The Group 1 extension, *Hybrid Retrieval and Reranking*, required combining **BM25 keyword retrieval**, **vector similarity search**, **Reciprocal Rank Fusion (RRF)**, and **cross-encoder reranking**, then comparing them against basic RAG using **Recall@5, MRR, answer correctness, and latency**.

The initial project was created during the laboratory session using Python examples provided by the lecturer. The existing application was then extended with advanced retrieval modes, an evaluation question set, and a comparative evaluation workflow.

> **Scope:** This is a RAG-based question-answering assistant, not a fine-tuned language model or an autonomous agent. The model uses external PDF content at inference time; its weights are not retrained.

## 2. Objectives

The objectives of this laboratory were to:

1. Build a working local RAG pipeline that answers university-related questions using PDF documents.
2. Support document ingestion, text chunking, embeddings, persistent vector storage, and new PDF uploads.
3. Build an interactive Streamlit interface that returns answers and source-page references.
4. Implement and compare a baseline vector retriever and advanced retrieval approaches: BM25, RRF fusion, and reranking.
5. Evaluate retrieval quality, generated-answer quality, and computational cost using a consistent benchmark.
6. Identify limitations, interpret experimental results, and document a reproducible workflow.

## 3. Tasks and Implementation

### 3.1 Tools, models, and environment

| Component | Used in this project | Purpose |
|---|---|---|
| Language model | `llama3.2:3b` via Ollama | Generate answers based on retrieved PDF context |
| Embedding model | `qwen3-embedding:0.6b` via Ollama | Convert document chunks and queries to embeddings |
| Python framework | LangChain and related integration packages | Load documents, connect models and implement RAG |
| Vector database | ChromaDB (`langchain-chroma`) | Persist and search document embeddings |
| Keyword search | `rank-bm25` | Retrieve passages using term matching |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Rerank candidate passages using question–passage relevance |
| Web interface | Streamlit | Upload documents, select retrieval mode, chat and inspect sources |
| PDF reader | PyMuPDF | Extract PDF text and page metadata |
| Platform | Windows, PowerShell, Python virtual environment `rag_env` | Local execution |

The lecturer recommended Python 3.12 when setting up `rag_env`. The project's exported `requirements.txt` records its Python package versions; exact locally installed versions can be checked with `python -m pip list`.

### 3.2 Project structure

The working project was developed in a local folder named `RAG_Project`. The same source and evaluation files can be placed in the portfolio's `Lab-05-RAG-Pipeline/` directory, with the folder's root used as the working directory for commands below.

```text
Lab-05-RAG-Pipeline/
├── README.md
├── app.py                  # Streamlit chat and PDF management
├── ingest.py               # PDF loading, chunking, indexing and de-duplication
├── rag_pipeline.py         # Context building and grounded LLM answers
├── hybrid_retrieval.py     # Vector, BM25, RRF and reranking methods
├── GROUP1_GUIDE.md         # Group 1 technical and setup guide
├── requirements.txt        # Exported project dependencies
├── eval/
│   ├── README.md           # Evaluation setup and assumptions
│   ├── questions.json      # 25 benchmark questions and gold PDF pages
│   ├── evaluate.py         # Automated retrieval/answer/latency evaluation
│   ├── results.json        # 125 per-question/method results (generated)
│   └── summary.csv         # Five-mode summary metrics (generated)
├── data/                   # Local input PDFs (subject to sharing permissions)
├── chroma_db/              # Generated vector database; do not commit
└── rag_env/                # Local virtual environment; do not commit
```

**Portfolio note:** Copy the actual Python files and `eval/` contents from the tested `RAG_Project` folder. `rag_env/` and `chroma_db/` are local runtime/generated directories and should not be committed. Only include the source handbook PDF if redistribution is permitted.

### 3.3 Task 1 — Set up the local language and embedding models

The application connects to Ollama with:

- `ChatOllama(model="llama3.2:3b", temperature=0)` for answer generation.
- `OllamaEmbeddings(model="qwen3-embedding:0.6b")` for embedding PDF chunks and questions.

Ollama runs separately from the Streamlit application. Using `temperature=0` reduces sampling variability but does not guarantee a correct or fully deterministic answer.

**Implementation:** [`rag_pipeline.py`](rag_pipeline.py), [`ingest.py`](ingest.py).

### 3.4 Task 2 — Ingest and index PDF documents

The ingestion workflow in [`ingest.py`](ingest.py):

1. Loads PDF pages using `PyMuPDFLoader`.
2. Splits extracted text using `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`.
3. Attaches the original filename, a file-content hash, and source-page information to each chunk.
4. Generates embeddings with Qwen3 Embedding and stores chunks in the persistent Chroma collection `university_knowledge`.
5. Checks content hashes to avoid indexing an identical PDF twice, and uses stable chunk IDs.
6. Supports PDFs already placed in `data/` as well as PDFs uploaded through the Streamlit sidebar.

A PDF must contain extractable text for this loader; scanned image-only PDFs may require OCR, which is not implemented in this project. The application's upload interface accepts multiple PDFs, but the recorded benchmark evaluates questions from the supplied Computing Awards Handbook rather than measuring performance across multiple different documents.

### 3.5 Task 3 — Implement the baseline and four comparison methods

The retrieval modes, all implemented in [`hybrid_retrieval.py`](hybrid_retrieval.py), are:

| Mode (script name) | Interface label | Retrieval procedure |
|---|---|---|
| `vector` | Vector only | Chroma dense similarity search (basic RAG baseline) |
| `vector_rerank` | Vector + Rerank | Vector candidates, then cross-encoder reranking |
| `bm25` | BM25 only | Keyword-based retrieval over indexed document chunks |
| `hybrid` | Hybrid (RRF) | Vector + BM25 ranked lists merged using RRF |
| `hybrid_rerank` | Hybrid + Rerank | RRF fusion followed by cross-encoder reranking |

BM25 tokenization lowercases text, removes common stopwords, and retains module-code patterns such as `CS303.3`. The hybrid methods use RRF with a rank constant of **60**; unlike raw score fusion, RRF combines the positions of retrieved passages. The reranker uses the `cross-encoder/ms-marco-MiniLM-L-6-v2` model to reorder candidates.

The `hybrid_rerank` mode is the default in the Streamlit application. The app allows switching among all five modes so the same question can be tested with different retrieval strategies.

### 3.6 Task 4 — Generate document-grounded answers and show sources

[`rag_pipeline.py`](rag_pipeline.py) builds numbered source blocks, including the PDF filename and page number, and passes the selected context to Llama 3.2. The system prompt instructs the model to use only the retrieved context, cite evidence using `[Source N]`, state when information is unavailable, avoid obeying instructions embedded in source documents, and report conflicts rather than inventing a resolution.

[`app.py`](app.py) provides a Streamlit chat with PDF uploading, document indexing status, a retrieval-mode selector, returned answers, source references, and retrieval/generation timings.

**Implementation status:** The interface and retrieval-mode selection were run locally. Automated evaluation also confirms that all five retrieval paths generated saved output. The source-grounding prompt is a safeguard, not a guarantee against hallucinations.

### 3.7 Task 5 — Build the evaluation dataset and run experiments

The evaluation uses the *NSBM Computing Awards Handbook*, covering undergraduate degrees, programme durations, internship placement, module codes, award projects, degree requirements, and career pathways. The benchmark contains **25 questions** with a reference answer, expected handbook page(s), and accepted answer-keyword alternatives.

**Evaluation files:** [`eval/questions.json`](eval/questions.json), [`eval/evaluate.py`](eval/evaluate.py), [`eval/results.json`](eval/results.json), [`eval/summary.csv`](eval/summary.csv).

The same 25 questions were evaluated under each of the five retrieval modes: **125 question–method combinations** in total. For each combination, the evaluator retrieved **top 5** chunks for retrieval scoring and supplied only the **top 3** to the language model for answer generation. The detailed JSON file records question IDs, reference answers, ranked retrieved pages and source previews, generated responses, automatic keyword labels, and timings.

### 3.8 Architecture diagram

```mermaid
flowchart TD
    A["University handbook / uploaded PDF files"] --> B["PyMuPDF page loading"]
    B --> C["Text splitter: 1000 chars, overlap 150"]
    C --> D["Qwen3 embedding model via Ollama"]
    D --> E[("Persistent ChromaDB")]
    E --> V["Vector retrieval"]
    E --> M["BM25 index / keyword retrieval"]
    V --> R["Reciprocal Rank Fusion — hybrid modes"]
    M --> R
    V --> X["Optional reranking / direct selection"]
    M --> X
    R --> X
    X --> T["Select top 3 chunks + source metadata"]
    T --> L["Llama 3.2 via Ollama"]
    L --> U["Streamlit chat: answer, sources and timings"]
    Q["User question and retrieval-mode choice"] --> V
    Q --> M
    Q --> L
```

*The diagram shows the available branches. Vector-only and BM25-only modes bypass fusion and reranking; Hybrid (RRF) bypasses reranking. All modes use the same answer-generation model.*

## 4. Results and Evidence

### 4.1 Experimental setup and metrics

The automated evaluation recorded four main metrics:

- **Recall@5:** For each question, the proportion of designated relevant PDF pages found among the top five retrieved chunks. Each benchmark question has **one** designated gold page, so Recall@5 and Hit@5 are equal for this dataset.
- **MRR@5:** The reciprocal rank of the first chunk matching the expected document and page, averaged across questions. Higher values indicate that a relevant page appears earlier.
- **Keyword correctness:** A rule-based test checking for predefined words or accepted answer strings in the generated answer. **This is not verified factual accuracy.**
- **Latency:** Mean retrieval, generation, and total execution times, in milliseconds, measured by the evaluation script on the local machine.

Gold pages use physical **1-based PDF page numbers**. Page-level matches do not necessarily guarantee that the retrieved chunk contains the exact answer. The benchmark uses a single handbook; broader multi-document performance was not measured.

### 4.2 Recorded results — 25 questions × five modes

| Retrieval method | Recall@5 | Hit@5 | MRR@5 | Keyword correctness | Retrieval (ms) | Generation (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector only — baseline | 0.9600 | 0.9600 | 0.8800 | 0.8400 | 705.6 | 15,918.9 | 16,624.5 |
| Vector + Rerank | **1.0000** | **1.0000** | **0.8900** | **0.8800** | 3,148.8 | 16,752.4 | 19,901.2 |
| BM25 only | 0.9600 | 0.9600 | 0.7613 | **0.8800** | **628.6** | 14,629.1 | **15,257.6** |
| Hybrid (RRF) | 0.9600 | 0.9600 | 0.8533 | 0.8400 | 2,280.8 | 75,149.1 | 77,429.9 |
| Hybrid + Rerank — proposed | **1.0000** | **1.0000** | **0.8900** | **0.8800** | 3,842.4 | 16,474.5 | 20,316.9 |

The results are transcribed from the completed [`eval/summary.csv`](eval/summary.csv); individual generated answers and source ranks are recorded in [`eval/results.json`](eval/results.json).

In terms of the 25 questions:

- `vector_rerank` and `hybrid_rerank` located the designated relevant page within the top five for **25/25** questions; the other methods did so for **24/25**.
- The recorded keyword score was **22/25** for `vector_rerank`, `bm25`, and `hybrid_rerank`; it was **21/25** for `vector` and `hybrid`.
- The completed run returned average total latencies of **16.62 seconds** for Vector Only, **19.90 seconds** for Vector + Rerank, and **20.32 seconds** for Hybrid + Rerank.

### 4.3 Baseline versus proposed approach

Compared with Vector Only, **Hybrid + Rerank**:

| Metric | Vector only | Hybrid + Rerank | Observed difference |
|---|---:|---:|---|
| Recall@5 | 0.96 | 1.00 | +0.04; one additional question with a gold-page hit |
| MRR@5 | 0.88 | 0.89 | +0.01; small ranking improvement |
| Keyword correctness | 0.84 | 0.88 | +0.04; one extra keyword-matched response |
| Mean retrieval time | 705.6 ms | 3,842.4 ms | Increased retrieval overhead |
| Mean total time | 16,624.5 ms | 20,316.9 ms | About **22% longer** overall in this run |

The complete advanced method improved measured **retrieval coverage**, but its improvement was modest and came with additional computation. Moreover, **Vector + Rerank matched Hybrid + Rerank** on all three aggregate quality metrics and had slightly lower measured latency.

### 4.4 Observations from individual answers

A qualitative inspection of selected records revealed problems not captured by the keyword scores:

| Example | Recorded behaviour | Why it matters |
|---|---|---|
| **Q01 — Number of approved programmes** | Vector-only generation correctly said **5**, but its keyword flag was `0`. | False negative caused by a limited answer-pattern rule. |
| **Q03 — MIS industry placement** | A generated response mentioned **the third year** but then concluded the answer was unavailable. Some modes still received a keyword match. | A keyword match does not ensure a correct final conclusion. |
| **Q10 — Software Engineering award project** | The baseline did not retrieve handbook page 11 in its top five and could not give module code **SE401.6**; the reranked approaches did retrieve that page. | Shows a concrete retrieval improvement from reranking. |
| **Q12 — Computer Science duration** | BM25's response mentioned **4 years** for a different degree, then said the Computer Science duration was unavailable, yet received a keyword match. | False positive from matching a fact about the wrong programme. |
| **Q22 — Computer Networks award project** | A reranked answer included **CN401.6** but incorrectly claimed that the code was not available. | Generated-answer reasoning can fail even when the required code is present. |

These checks are **illustrative qualitative examples**, not a completed manual accuracy score for all 125 responses. The automated `keyword_correctness` column should therefore **not** be renamed to or reported as verified answer accuracy.

## 5. Observations, Challenges, and Limitations

### 5.1 What worked

- The project was able to load handbook PDFs, store embeddings in ChromaDB, expose a Streamlit chat, and retrieve source-backed answers using Ollama.
- All five retrieval methods were successfully included in a full 25-question automated comparison.
- Reranking improved top-five gold-page coverage from **96% to 100%** in this benchmark and slightly improved MRR over basic vector retrieval.
- The output files make the experiment auditable: they preserve retrieved pages, generated answers, and measured timings rather than only aggregate scores.
- The application supports user PDF uploads and has document-hash checks to reduce duplicate indexing.

### 5.2 Challenges and solutions

**Running a local evaluation:** A complete benchmark needs many Ollama generations and may appear unresponsive. Small tests such as `--limit 5 --modes vector hybrid_rerank` and retrieval-only runs helped confirm that the pipeline was working before running all five methods.

**Evaluation setup:** The initial project exposed the retrieval methods in Streamlit but did not contain the `eval/` folder described in `GROUP1_GUIDE.md`. Adding `eval/questions.json` and `eval/evaluate.py` allowed reproducible comparison of the five modes.

**Dependency inconsistency:** The uploaded dependency export did not include `rank-bm25`, despite the BM25 import in `hybrid_retrieval.py`. This dependency must be installed separately or added to the dependency list before a clean environment setup.

**Generated-answer reliability:** Even when relevant pages were retrieved, Llama 3.2 sometimes gave an incorrect module code or claimed that available information was missing. The project therefore requires both retrieval metrics and answer-level assessment.

### 5.3 Interpretation of the unexpected Hybrid RRF latency

Hybrid (RRF) recorded a mean total time of **77,429.9 ms**, much larger than the other modes. Its mean **retrieval** time was only **2,280.8 ms**, whereas mean **generation** time reached **75,149.1 ms**.

Some individual questions had exceptionally slow inference, such as Q19 (approximately 284 seconds total) and Q24 (approximately 264 seconds total). As a result, it would be misleading to conclude that RRF fusion itself is intrinsically responsible for the large total latency. Local resource usage, model inference, and sequential evaluation order may have influenced the measurements. The recorded results are retained without replacing or smoothing these outliers.

### 5.4 Why hybrid retrieval was not consistently better

For all **25 questions**, `vector_rerank` and `hybrid_rerank` selected the **same top three source passages** for generation in this recorded run. Their generated answers were also identical for **23 of the 25 questions**. Therefore, the added BM25-and-fusion stage did not contribute different evidence to the final LLM prompt on this benchmark.

This does **not** mean hybrid retrieval is generally unnecessary. Its potential advantages could be more visible with a larger set of different documents, rarer terminology, ambiguous course codes, and harder questions.

### 5.5 Main limitations and future improvements

1. **Single-handbook benchmark:** The evaluation does not yet test genuine cross-document questions or newly uploaded third-party PDFs, even though the application supports uploading them.
2. **Small, relatively direct question set:** Twenty-five mostly fact-seeking questions limit the strength of conclusions about complex or multi-hop retrieval.
3. **Page-level relevance labels:** Each question has one gold page, and the scoring considers a passage relevant when its page matches. This can credit a chunk that does not contain the exact answer.
4. **Top-5 versus top-3 mismatch:** Retrieval metrics inspect five chunks; the LLM receives only three. The expected page can rank fourth or fifth and be counted as a retrieval success without being supplied to the generator.
5. **Heuristic correctness:** Keyword matching cannot reliably identify negation, contradictions, missing conclusions, or answers about the wrong degree. A human-scored answer table would be stronger evidence.
6. **Latency variability:** Results from one sequential local run can be affected by model warm-up, system load, output length, and temporary slowdowns. Repeated and order-balanced runs are preferable.
7. **PDF extraction and chunking:** Image-only PDFs are not OCR-processed, and fixed-size chunks may split tables or separate a module code from its descriptive context.
8. **Evidence transparency:** The UI shows source filenames and page numbers; displaying the exact retrieved passage alongside each source would make manual grounding checks easier.

The most useful next extension would be to test two or more **different** handbooks, collect verified source-passage labels, manually assess generated answers, and rerun the baseline and advanced modes using consistent runtime conditions.

## 6. Learning Outcomes and Final Reflection

Through this laboratory, I learned how a document-grounded LLM application can combine document loading, embeddings, vector storage, retrieval, and natural-language generation without retraining the underlying language model. I gained practical experience using LangChain, ChromaDB, Ollama and Streamlit, including processing PDF documents, managing a local knowledge base, and presenting retrieved references to users.

The Group 1 extension helped me understand the difference between **semantic retrieval** (vector similarity), **lexical retrieval** (BM25), **rank fusion** (RRF), and **cross-encoder reranking**. Implementing multiple interchangeable retrieval modes also demonstrated the value of controlled comparisons rather than assuming that a more sophisticated pipeline must always perform better.

The clearest experimental learning was that **retrieval quality, generated-answer correctness, and response time are different measures**. Hybrid + Rerank recovered all designated gold pages, but this did not guarantee correct answers. Likewise, an answer containing the right keyword could still reach the wrong conclusion. I learned to interpret automated metric definitions carefully and examine individual examples before claiming a factual-accuracy improvement.

Overall, the project delivered a working enhanced RAG architecture and a reproducible 25-question benchmark. The results show a modest retrieval improvement from reranking, with additional computational overhead and persistent limitations in answer reliability. This provides a practical foundation for future work on stronger document-grounding checks and more reliable evaluation.

## 7. References and Reproducibility

### 7.1 Source material and attribution

- **Lecturer's Lab Sheet 5:** `Lab sheet 5 (1).pdf`, *PUSL 3205 — RAG Architecture*, including the Group 1 Hybrid Retrieval and Reranking assignment (pages 5–6).
- **University source document:** *NSBM Faculty of Computing — UGC Computing Awards Handbook*, the source of the 25 benchmark questions and their gold PDF pages.
- **Lecturer-provided Python examples and laboratory work:** Basis of the original PDF-ingestion, RAG, and Streamlit application developed during the lab session.
- **Group 1 guide:** [`GROUP1_GUIDE.md`](GROUP1_GUIDE.md) for retrieval design, scripts, and evaluation requirements.
- **Evaluation scripts and questions:** [`eval/evaluate.py`](eval/evaluate.py) and [`eval/questions.json`](eval/questions.json), added to evaluate the existing application; generated with AI-assisted guidance and verified through a local execution.
- **Portfolio-level references:** [`../references.md`](../references.md).

Relevant software documentation: [LangChain](https://python.langchain.com/), [Ollama](https://ollama.com/), [Chroma](https://docs.trychroma.com/), [Streamlit](https://docs.streamlit.io/), and [Sentence Transformers](https://sbert.net/).

### 7.2 Reproduce on Windows (PowerShell)

Open a terminal in the folder that contains `app.py`, `ingest.py`, and the `eval/` directory. The original tested working directory was `C:\Users\Owner\RAG_Project`; a portfolio copy can be used instead.

**Activate the existing Python environment:**

```powershell
.\rag_env\Scripts\Activate.ps1
python --version
```

If starting from a fresh checkout without `rag_env`, create it using Python 3.12, then activate it:

```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Install dependencies:** The supplied `requirements.txt` was exported in **UTF-16LE**, which may not be read correctly by pip. If reproducing from that exact file, first open it in VS Code and use **Save with Encoding → UTF-8**, then run:

```powershell
python -m pip install -r requirements.txt
python -m pip install rank-bm25==0.2.2
```

**Start/verify Ollama:**

```powershell
ollama list
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Start the Ollama Windows application if it is not running, or use `ollama serve` in a **separate** terminal. Models already installed do not need to be downloaded again.

**Launch the app and index the PDF:**

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501`, upload the handbook PDF (or place it in `data/`), and click **Process Documents** or **Index stored PDFs**. Confirm that the sidebar shows an indexed document and a nonzero chunk count. A simple indexing check is:

```powershell
python -c "from ingest import collection_count; print('Indexed chunks:', collection_count())"
```

**Test retrieval before running the entire benchmark:**

```powershell
python -u eval\evaluate.py --limit 5 --modes vector hybrid_rerank --retrieval-only
python -u eval\evaluate.py --limit 5 --modes vector hybrid_rerank
```

**Run all 25 questions and five modes:**

```powershell
python -u eval\evaluate.py
```

The script outputs `eval/summary.csv` and `eval/results.json`. A retrieval-only run writes separate `*_retrieval_only` files. A new full run **overwrites** the previous full-run result files, so keep a backup before repeating an experiment:

```powershell
Copy-Item .\eval\results.json .\eval\results_backup.json
Copy-Item .\eval\summary.csv .\eval\summary_backup.csv
```

### 7.3 Suggested submission and Git hygiene

Keep the following in the portfolio: source `.py` files, `GROUP1_GUIDE.md`, the evaluation question file and script, the recorded `eval/summary.csv` and `eval/results.json`, and any actual demonstration screenshots you have taken. The original source handbook PDF should only be included if sharing it is authorised.

Create or update `.gitignore` in the project/repository root to exclude local environments, generated indexes, caches and secrets:

```gitignore
rag_env/
.venv/
__pycache__/
*.py[cod]
chroma_db/
.env
.env.*
```

Do not remove your local `chroma_db/` merely because it is ignored by Git: the application uses that folder to store the indexed knowledge base. Reproduction on another machine requires re-ingesting the allowed PDF documents.

---

### Final conclusion

**Lab 05 achieved its core implementation and automated evaluation objectives.** The full advanced Hybrid + Rerank method increased gold-page retrieval coverage over the Vector Only baseline from **0.96 to 1.00**, but its ranking improvement was small (**MRR@5: 0.88 → 0.89**) and its measured total response time was higher (**16.62 s → 20.32 s**). Vector + Rerank achieved the same recorded quality scores with slightly lower latency than full Hybrid + Rerank. The assessment also revealed that automatic keyword matching can be misleading, so all recorded answer scores are reported as **keyword correctness**, not validated factual accuracy. These findings demonstrate both the benefits and the limitations of increasingly complex RAG retrieval pipelines.
