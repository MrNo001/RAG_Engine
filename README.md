# LexiSearch

LexiSearch is a Python toolkit for **hybrid lexical + dense retrieval**, **cross-encoder reranking**, and **retrieval-augmented generation (RAG)** over chunked text. It is built around normalized documents and passage artifacts, with a focus on reproducible pipelines and a small local Streamlit UI for inspection and scripting.

Typical use cases:

- Experiment with **BM25** and **embedding-based search** on the same passage corpus.
- Fuse rankings with **reciprocal rank fusion (RRF)** and optionally **rerank** with a cross-encoder.
- Compare **answers with retrieved context** versus **plain LLM answers** using a **local Hugging Face causal model** (for example instruction-tuned chat models).

The reference dataset flow uses **[Tech-QA](https://huggingface.co/datasets/rojagtap/tech-qa)** from Hugging Face; generic dataset ingestion from other Hub datasets is also supported.

---

## Repository layout

| Path | Role |
|------|------|
| `src/lexisearch/` | Core library (import as `lexisearch`). |
| `scripts/` | Command-line entry points; most read configuration from **environment variables**. |
| `frontend/` | Streamlit app for browsing data, inspecting indexes, and running scripts from the browser. |
| `data/` | Default location for JSONL artifacts, pickle indexes, and run outputs (gitignored or sample files as present). |
| `docker-compose.yml` | Optional **Qdrant** service for vector storage experiments. |

---

## Python package modules

The library is organized by concern:

### `lexisearch.datasets`

Loads and normalizes data from Hugging Face (`datasets`), validates rows, and writes **JSONL** document artifacts. Includes **`techqa`**: helpers to load `rojagtap/tech-qa` splits and map examples to `NormalizedDocument` records.

### `lexisearch.passages`

Turns documents into **`Passage`** records: chunking, validation, and JSONL I/O. Chunk size, overlap, and per-document chunk limits are configurable.

### `lexisearch.bm25`

A **BM25Okapi-style** index over passages: tokenization, IDF statistics, scoring, and **pickle** persistence (`save` / `load`).

### `lexisearch.vector`

**Sentence-transformer** embeddings, an in-memory **vector index** (NumPy dot-product search when embeddings are normalized), build/save/load pipelines, and optional performance logging.

### `lexisearch.retrieval`

- **`PickleVectorRetriever`**: loads a saved vector index and runs dense retrieval for a query string (re-embeds the query with the same model settings).
- **`hybrid_rrf`**: **RRF** merge over multiple ranked lists (`RankedId`, `rrf_merge`).

### `lexisearch.rerank`

**CrossEncoderReranker**: reranks query–passage pairs with `sentence_transformers.CrossEncoder` (for example MS MARCO–style models).

### `lexisearch.llm`

- **`LLMClient`**: small protocol for text generation.
- **`LocalModelClient`**: local inference with **Transformers** + **PyTorch** for causal LMs (chat templates / generation settings via `LocalModelConfig`).

### `lexisearch.rag`

Builds cited context blocks from passages and implements **`answer_question`** (sources required) and **`answer_question_without_rag`** (model-only baseline).

---

## Requirements

- **Python 3.10+** (recommended).

Install dependencies according to what you use:

| Area | Packages (indicative) |
|------|------------------------|
| Core indexing & retrieval | `numpy`, `datasets`, `sentence-transformers` |
| Streamlit UI | `streamlit` |
| Local LLM (RAG scripts) | `torch`, `transformers` |
| Qdrant upload script | `qdrant-client` (and a running Qdrant, e.g. via Docker) |

There is no bundled `requirements.txt` in this repo; install the subsets you need with `pip`.

---

## Running code from this repo

The package lives under `src/`. From the repository root:

**Windows (PowerShell)**

```powershell
$env:PYTHONPATH = "src"
python scripts/build_techqa_indexes.py
```

**Linux / macOS**

```bash
export PYTHONPATH=src
python scripts/build_techqa_indexes.py
```

Alternatively, add `src` to `PYTHONPATH` in your IDE or virtual environment permanently.

---

## Quick start: Tech-QA end-to-end

1. Ensure `PYTHONPATH` includes `src` and install `datasets`, `numpy`, `sentence-transformers`, and (for RAG) `torch`, `transformers`.

2. Build documents, passages, BM25 index, and in-memory vector index (defaults under `data/`):

   ```bash
   python scripts/build_techqa_indexes.py
   ```

   Useful environment variables (all optional): `TECHQA_SPLIT`, `TECHQA_SAMPLE_N`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBED_MODEL`, paths such as `TECHQA_DOCS_PATH`, `TECHQA_BM25_INDEX_PATH`, `TECHQA_VECTOR_INDEX_PATH`, and BM25 hyperparameters `BM25_K1`, `BM25_B`.

3. Query BM25 or the vector index alone, or run hybrid RRF:

   - `scripts/query_bm25_index.py`
   - `scripts/query_vector_index.py`
   - `scripts/query_hybrid_retrieval.py`

4. For **RAG**, set **`MODEL_PATH`** to a local folder containing a full Hugging Face model export (including `config.json` and tokenizer files), then run:

   ```bash
   python scripts/answer_rag_local.py
   ```

   Key variables include `QUERY`, `BM25_INDEX_PATH`, `VECTOR_INDEX_PATH`, `EMBED_MODEL`, reranker `RERANK_MODEL`, fusion sizes `BM25_K` / `VEC_K` / `HYBRID_K`, and generation knobs on the local client (`MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`).

5. Batch comparison on Tech-QA (RAG vs plain) uses `scripts/compare_techqa_rag_vs_plain.py` with similar index and model settings.

---

## Generic Wikipedia-style sample (optional)

`scripts/build_dataset_artifact.py` samples a Hugging Face dataset (default `pszemraj/simple_wikipedia`) into a JSONL file. Then `build_passages_artifact.py`, `build_bm25_index.py`, and `build_vector_index.py` can be run in sequence on that artifact. Environment variables are documented in each script’s use of `os.getenv`.

---

## Local Streamlit UI

```bash
python scripts/run_frontend.py
```

This starts Streamlit with `frontend/app.py`. Tabs include:

- **Query Data**: load Tech-QA splits and preview questions.
- **Indexes**: load BM25 and pickle vector indexes and show summaries.
- **Run Scripts**: execute any of the pipeline/query scripts with a small env-var block (same scripts as in `scripts/`).

---

## Optional: Qdrant

`docker-compose.yml` starts Qdrant on ports **6333** (REST) and **6334** (gRPC). The script `scripts/build_qdrant_vector_index.py` embeds passages and uploads vectors to a collection (requires `qdrant-client`). Use this when you want to experiment with an external vector database instead of the default pickle-backed in-memory index.

---

## Design notes

- **Artifacts**: documents and passages are **JSONL**; BM25 and dense indexes are primarily **pickle** files for local iteration speed.
- **Hybrid search**: BM25 and dense retrieval produce separate ranked lists; **RRF** merges them without score calibration.
- **RAG**: retrieved passages are formatted with citation labels; the prompt instructs the model to answer from sources and cite `[S1]`, `[S2]`, etc.

---

## License

Add a `LICENSE` file to the repository if you intend to distribute this project; none is included by default in this layout.
