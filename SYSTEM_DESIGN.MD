
# System Design — RAG Document Q&A

**Author:** Adepu Harshavardhan
**Project:** RAG Document Q&A System
**GitHub:** https://github.com/Adepuharshavardhan2001/RAG-DOC-QA

---

## 1. Problem Statement

Students and researchers spend hours reading 50–300 page research papers, textbooks, and technical reports to find specific information — definitions, dataset details, ablation results, and formulas. Standard search (`Ctrl+F`) only finds exact keyword matches and cannot answer natural-language questions like *"What is the difference between GCN and GAT?"*

**This project solves that.** A user uploads a document (`.pdf`, `.docx`, `.txt`, `.md`, or `.csv`) and asks questions in plain English. The system returns precise, page-cited answers grounded in the document — with strict safeguards against hallucination.

---

## 2. High-Level Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ USER (Browser)                                              │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ Django Application (DRF + Rate Throttling)                  │
│ ┌──────────────────────────────────────────────────────┐    │
│ │ JWT Authentication Layer (Access + Auto-Refresh)     │    │
│ └──────────────────────────────────────────────────────┘    │
│ ┌──────────────────────────────────────────────────────┐    │
│ │ Input Guardrail (prompt injection, short queries)    │    │
│ └──────────────────────────────────────────────────────┘    │
│ ┌──────────────────────────────────────────────────────┐    │
│ │ RAG Pipeline (rag_engine.py)                         │    │
│ │ ┌─────────────────┐ ┌─────────────────────────┐      │    │
│ │ │ Vector Search   │ │ BM25 Keyword Search     │      │    │
│ │ │ (ChromaDB)      │ │ (rank_bm25)             │      │    │
│ │ └────────┬────────┘ └────────────┬────────────┘      │    │
│ │          └─────────┬─────────────┘                   │    │
│ │                    ▼                                 │    │
│ │     Reciprocal Rank Fusion (RRF, Top 15)             │    │
│ │                    ▼                                 │    │
│ │     Cross-Encoder Re-ranker (Top 5)                  │    │
│ │                    ▼                                 │    │
│ │     LLM Generation (Groq, Page-Cited)                │    │
│ └──────────────────────────────────────────────────────┘    │
└────────────────────────┬────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌───────────┐    ┌────────────┐   ┌─────────────┐
│ ChromaDB  │    │ HuggingFace│   │ Groq API    │
│ (local)   │    │ Models     │   │ (LLM)       │
│           │    │ (local)    │   │ (external)  │
└───────────┘    └────────────┘   └─────────────┘
```

---

## 3. Component Breakdown

### 3.1 Django REST API
- Handles HTTP requests, JWT authentication, rate throttling, and multi-format document validation.
- Endpoints: `/api/auth/login/`, `/api/auth/refresh/`, `/api/upload/`, and `/api/query/`.
- Uses `SimpleJWT` for stateless authentication and DRF `AnonRateThrottle` / `UserRateThrottle`.

### 3.2 Multi-Format Document Ingestion (Up to 50 MB / 300+ Pages)
- **Supported formats:** `.pdf` (via PyMuPDF), `.docx` paragraphs and tables (via `python-docx`), and `.txt`, `.md`, `.csv` plain-text files.
- **Validation:** Enforces a 50 MB file size cap, extension allowlist, and `%PDF-` / `PK\x03\x04` magic-byte header verification.
- **Page & section metadata:** PDF chunks retain exact page numbers; `.docx` and text files are partitioned into ~3,000-character virtual pages so citations remain consistent across formats.
- **Summary chunk:** A synthetic chunk containing the opening 1,500 characters and document page count is prepended so metadata queries ("What is the title?") retrieve reliably.

### 3.3 Embedding Layer
- **Model:** `BAAI/bge-small-en-v1.5` via HuggingFace (lazy-loaded via `@lru_cache`, `embed_batch_size=32` for fast indexing on 50–300 page files).
- **Why:** Free, runs locally on CPU with 384-dimensional vectors, zero per-token API cost.

### 3.4 Vector Store — ChromaDB
- Persistent local storage (`chroma_db/` directory) with isolated per-user collections (`user_<id>`).

### 3.5 Hybrid Retrieval & Cross-Encoder Re-Ranking
- **Vector search:** Top 25 chunks by cosine similarity.
- **BM25 keyword search:** Top 25 chunks by lexical term frequency (`BM25Okapi`).
- **Reciprocal Rank Fusion (RRF):** Merges both ranked `(chunk, page)` lists into the top 15 candidates.
- **Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`):** Re-ranks the top 15 candidates against the query and selects the top 5 chunks for the LLM context window.

### 3.6 LLM — Groq (`openai/gpt-oss-120b`)
- Low-latency inference (<2s) constrained strictly to the `[Page X]` context blocks with explicit instructions to preserve terminology/formulas, cite pages, and refuse out-of-scope questions.

---

## 4. Evaluation

**Test document:** *"A Comprehensive Survey on Graph Neural Networks"* (20 pages, IEEE).
**Benchmark suite:** 18 questions across 5 categories (`api/evaluation.py`).

| Category | Questions | Passed |
|---|---|---|
| Factual retrieval | 5 | 5/5 |
| Taxonomy | 2 | 2/2 |
| Multi-item retrieval | 3 | 2/3 |
| Reasoning / synthesis | 2 | 2/2 |
| Hallucination refusal | 6 | 6/6 |
| **Total** | **18** | **17/18 (94.4%)** |