# Production RAG Document Q&A System

A multi-document, JWT-authenticated Retrieval-Augmented Generation (RAG) web application built with **Django**, **Django REST Framework**, **LlamaIndex**, **ChromaDB**, and **Groq**. Users can upload documents across multiple formats, manage isolated per-user vector collections, scope queries to a single file or across their entire library, and receive grounded, page-cited answers protected against prompt injection and hallucination.

---

## Key Features

* **Multi-Format Document Ingestion:** Supports `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` files (up to 50 MB) with extension and magic-byte header validation.
* **Hybrid Retrieval Pipeline:**
  * **Dense Vector Search:** Local embeddings via `BAAI/bge-small-en-v1.5` stored in persistent **ChromaDB** collections (`user_{id}`).
  * **Lexical Keyword Search:** Exact term matching with **BM25 (`rank_bm25`)** for numbers, acronyms, and medical/technical identifiers.
  * **Reciprocal Rank Fusion (RRF):** Merges dense and sparse rankings before re-ranking.
  * **Cross-Encoder Re-Ranking:** Scores top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` with dynamic `top_k` expansion (`top_k=8` for multi-topic queries, `top_k=5` for focused queries).
* **Sentence-Aligned Chunking & Summary Augmentation:** Uses LlamaIndex `SentenceSplitter` (`chunk_size=600`, `chunk_overlap=80`) alongside an auto-generated document summary node to preserve numerical values and boundary integrity.
* **Multi-Document Library & Scoping:** Users can view indexed documents, filter queries to a specific `document_id` or search across all uploaded documents, and delete documents along with their corresponding vector embeddings.
* **Hallucination & Security Guardrails:**
  * Strict grounding prompt requiring exact terminology, verbatim acronym usage, step-by-step math, and page citations (`(Page X)`), with explicit refusal when context is missing.
  * Pre-retrieval prompt-injection and jailbreak pattern filtering.
  * Per-user authentication and data isolation via **SimpleJWT** (`access` + `refresh` tokens).
* **Automated Evaluation & Unit Testing:** Includes a RAG evaluation suite (`api/evaluation.py` / `run_eval.py`) and 12 mocked Django unit tests (`api/tests.py`) covering file validation, RRF fusion, guardrails, and JWT API permissions.

---

## System Architecture

```text
Client (Browser UI / REST API)
   │  JWT Auth (/api/auth/login/, /api/auth/refresh/)
   ▼
Django + DRF Backend (api/views.py)
   ├── Upload & Validation (api/models.py: magic bytes, size check)
   │      └── PyMuPDF / python-docx / Plaintext Extractor
   │             └── Summary Chunk + SentenceSplitter (600/80)
   │                    └── BAAI/bge-small-en-v1.5 ──► ChromaDB (user_{id})
   │
   └── Query Pipeline (api/rag_engine.py)
          ├── Prompt-Injection Guardrail Check
          ├── Dense Retrieval (ChromaDB) + Sparse Retrieval (BM25)
          ├── Reciprocal Rank Fusion (RRF)
          ├── Cross-Encoder Re-Ranking (ms-marco-MiniLM-L-6-v2)
          └── Groq LLM Generation (openai/gpt-oss-120b) ──► Cited Answer
