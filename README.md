Production RAG Document Q&A System
A multi-document, JWT-authenticated Retrieval-Augmented Generation (RAG) web application built with Django, Django REST Framework, LlamaIndex, ChromaDB, and Groq. Users can upload documents across multiple formats, manage isolated per-user vector collections, scope queries to a single file or across their entire library, and receive grounded, page-cited answers protected against prompt injection and hallucination.

Key Features
Multi-Format Document Ingestion: Supports .pdf, .docx, .txt, .md, and .csv files (up to 50 MB) with extension and magic-byte header validation.

Hybrid Retrieval Pipeline:

Dense Vector Search: Local embeddings via BAAI/bge-small-en-v1.5 stored in persistent ChromaDB collections (user_{id}).

Lexical Keyword Search: Exact term matching with BM25 (rank_bm25) for numbers, acronyms, and medical/technical identifiers.

Reciprocal Rank Fusion (RRF): Merges dense and sparse rankings before re-ranking.

Cross-Encoder Re-Ranking: Scores top candidates using cross-encoder/ms-marco-MiniLM-L-6-v2 with dynamic top_k expansion (top_k=8 for multi-topic queries, top_k=5 for focused queries).

Sentence-Aligned Chunking & Summary Augmentation: Uses LlamaIndex SentenceSplitter (chunk_size=600, chunk_overlap=80) alongside an auto-generated document summary node to preserve numerical values and boundary integrity.

Multi-Document Library & Scoping: Users can view indexed documents, filter queries to a specific document_id or search across all uploaded documents, and delete documents along with their corresponding vector embeddings.

Hallucination & Security Guardrails:

Strict grounding prompt requiring exact terminology, verbatim acronym usage, step-by-step math, and page citations ((Page X)), with explicit refusal when context is missing.

Pre-retrieval prompt-injection and jailbreak pattern filtering.

Per-user authentication and data isolation via SimpleJWT (access + refresh tokens).

Automated Evaluation & Unit Testing: Includes a RAG evaluation suite (api/evaluation.py / run_eval.py) and 12 mocked Django unit tests (api/tests.py) covering file validation, RRF fusion, guardrails, and JWT API permissions.

System Architecture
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

Tech Stack
Backend: Python 3.11+, Django, Django REST Framework, SimpleJWT, Gunicorn

RAG & NLP: LlamaIndex, ChromaDB, HuggingFace Embeddings (BAAI/bge-small-en-v1.5), Sentence-Transformers (cross-encoder/ms-marco-MiniLM-L-6-v2), rank-bm25

Document Parsing: PyMuPDF (pymupdf), python-docx

LLM Inference: Groq API (openai/gpt-oss-120b)

Database: SQLite (metadata & user accounts) + ChromaDB (persistent vector storage)

Project Structure
rag_doc-qa/
├── api/
│   ├── migrations/          # Django database migrations
│   ├── evaluation.py        # RAG retrieval & faithfulness evaluation helpers
│   ├── models.py            # Document model & magic-byte file validator
│   ├── rag_engine.py        # Extraction, chunking, hybrid RRF, reranking & Groq QA
│   ├── tests.py             # Unit tests for validation, RRF, guardrails & endpoints
│   ├── urls.py              # API route definitions
│   └── views.py             # Upload, query, document list & delete endpoints
├── core/
│   ├── settings.py          # Django, JWT, media, and ChromaDB settings
│   ├── urls.py              # Root URL routing
│   └── wsgi.py              # WSGI entry point for Gunicorn
├── templates/
│   └── index.html           # Single-page frontend with JWT login, upload & Q&A UI
├── manage.py
├── requirements.txt
├── run_eval.py              # CLI evaluation runner
└── SYSTEM_DESIGN.MD         # Detailed architecture and design notes

Local Setup & Installation
1. Clone the Repository
git clone https://github.com/Adepuharshavardhan2001/rag_doc-qa.git
cd rag_doc-qa

2. Create & Activate a Virtual Environment
Windows (Command Prompt / PowerShell):

python -m venv venv
venv\Scripts\activate

Linux / macOS:

python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

4. Configure Environment Variables
Create a .env file in the project root:

DJANGO_SECRET_KEY=your-random-secret-key
DEBUG=True
ALLOWED_HOSTS=127.0.0.1,localhost
GROQ_API_KEY=your_groq_api_key

5. Initialize the Database & Create a User
python manage.py migrate
python manage.py createsuperuser

6. Run Tests & Start the Server
python manage.py test
python manage.py runserver

Open http://127.0.0.1:8000 in your browser and sign in with your superuser credentials.

API Endpoints
Method

Endpoint

Auth

Description

POST

/api/auth/login/

Public

Obtain JWT access and refresh tokens

POST

/api/auth/refresh/

Public

Refresh an expired JWT access token

POST

/api/upload/

JWT

Upload, validate, chunk, and index a document

GET

/api/documents/

JWT

List all processed documents for the current user

DELETE

/api/documents/<doc_id>/

JWT

Delete a document file, DB record, and vector chunks

POST

/api/query/

JWT

Query a specific document (document_id) or all documents

Production Deployment (Ubuntu EC2 + Systemd)
Provision Instance: Ubuntu 24.04 LTS (t3.small or t3.medium with 2–4 GB RAM and 20 GB EBS storage).

Install Runtime & Clone:

sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git
git clone https://github.com/Adepuharshavardhan2001/rag_doc-qa.git
cd rag_doc-qa
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

Configure Production .env & Static Files:
Set DEBUG=False and add your EC2 public IP/domain to ALLOWED_HOSTS in .env, then run:

python manage.py migrate
python manage.py collectstatic --noinput
python manage.py createsuperuser

Run Gunicorn via systemd:

gunicorn core.wsgi:application --bind 0.0.0.0:8000 --workers 1 --timeout 120
