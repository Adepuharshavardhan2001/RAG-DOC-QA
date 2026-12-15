# RAG Document Q&A System

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **Django**, **LlamaIndex**, and **Groq LLMs**, deployed on **AWS EC2**. Users can authenticate, upload multi-format documents (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`), index them using a hybrid dense + sparse retrieval pipeline with cross-encoder reranking, and query them with grounded, page-cited answers and prompt-injection guardrails.

**Live Application:** `http://16.176.166.127:8000`  
**Repository:** `https://github.com/Adepuharshavardhan2001/RAG-DOC-QA`

---

## Table of Contents

1. [System Architecture & Pipeline](#system-architecture--pipeline)
2. [Key Features](#key-features)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Evaluation Results](#evaluation-results)
6. [Local Development Setup](#local-development-setup)
7. [End-to-End AWS EC2 Production Deployment](#end-to-end-aws-ec2-production-deployment)
8. [Operations & Maintenance](#operations--maintenance)

---

## System Architecture & Pipeline


[User Browser]
      │  (HTTP / Session Auth)
      ▼
[Gunicorn WSGI Server :8000] ──► [Django Web App (core / api / templates)]
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼ (Document Ingestion)                                          ▼ (Query & Retrieval)
[Multi-Format Parser]                                           [Prompt-Injection Guardrails]
 (.pdf, .docx, .txt, .md, .csv)                                         │
        │                                                               ▼
        ▼                                                       [Hybrid Retriever]
[Text Chunking + Metadata]                                       ├─ Dense Vector Search (Embeddings)
        │                                                        └─ Sparse Keyword Search (BM25)
        ▼                                                               │
[Vector + BM25 Index Store] ◄───────────────────────────────────────────┘
                                                                        │
                                                                        ▼
                                                        [Reciprocal Rank Fusion (RRF)]
                                                                        │
                                                                        ▼
                                                        [Cross-Encoder Reranker]
                                                                        │
                                                                        ▼
                                                        [Groq LLM Inference API]
                                                                        │
                                                                        ▼
                                                        [Grounded Answer + Page Citations]
```

### End-to-End Workflow
1. **Authentication:** Users sign in via Django's session-based authentication before accessing upload or query endpoints.
2. **Ingestion & Chunking:** Uploaded files (up to 50 MB) are parsed by file type, split into overlapping text chunks with page/section metadata, and indexed for both semantic and lexical search.
3. **Hybrid Retrieval & Fusion:** Incoming queries execute parallel dense vector similarity search and sparse BM25 keyword retrieval, merging results via Reciprocal Rank Fusion (RRF).
4. **Reranking & Guardrails:** Top fused candidates are scored by a cross-encoder reranker, screened against prompt-injection attempts, and passed as strict context to the Groq LLM.
5. **Grounded Response:** The LLM generates answers strictly from retrieved passages with explicit page/section citations and refuses out-of-context queries.

---

## Key Features

- **Multi-Format Document Ingestion:** Supports `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` documents (up to 50 MB) with automatic page/section tracking.
- **Scoped or Multi-Document Q&A:** Query a single selected document or search across all uploaded documents simultaneously.
- **Hybrid Retrieval + Cross-Encoder Reranking:** Combines semantic embeddings, BM25 keyword matching, RRF fusion, and cross-encoder reranking to handle both conceptual questions and exact metric/terminology lookups.
- **Low-Latency Groq Inference:** Uses the Groq API for fast response generation with source page citations.
- **Security & Guardrails:** Session-authenticated UI, environment-isolated API keys, and prompt-injection defenses.
- **Automated Evaluation Benchmark:** Includes `run_eval.py` covering 18 test cases (factual lookup, multi-chunk synthesis, out-of-context refusal, and adversarial prompt injection) with a **94.4% pass rate**.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Server** | Python 3.12, Django, Gunicorn |
| **RAG & Retrieval** | LlamaIndex, Hybrid Vector + BM25 Search, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranker |
| **ML & NLP Runtime** | PyTorch (CPU-only), Hugging Face Sentence Transformers, NLTK (`stopwords`, `punkt_tab`) |
| **LLM Provider** | Groq API |
| **Database** | SQLite (Django ORM for users, sessions, and document metadata) |
| **Cloud & DevOps** | AWS EC2 (`t3.small`, Ubuntu 24.04 LTS), Linux `systemd`, Docker & Docker Compose |

---

## Project Structure


RAG-DOC-QA/
├── api/                  # Document parsers, hybrid RAG engine, views, models, and URLs
├── core/                 # Django settings, WSGI/ASGI entry points, and root URL routing
├── templates/            # HTML templates for login, document upload, and Q&A interface
├── manage.py             # Django management CLI
├── run_eval.py           # 18-question automated RAG evaluation suite
├── requirements.txt      # Python package dependencies
├── build.sh              # Static asset collection and database migration script
├── dockerfile            # Production container definition
├── docker-compose.yml    # Multi-container orchestration setup
└── SYSTEM_DESIGN.MD      # Architecture deep-dive and retrieval design notes
```

---

## Evaluation Results

Evaluated using `python run_eval.py` across an 18-question benchmark suite:

- **Overall Pass Rate:** `94.4%` (`17 / 18` passed)
- **Covered Scenarios:** Exact entity/metric extraction, cross-section summarization, page citation accuracy, out-of-scope abstention, and prompt-injection resistance.

---

## Local Development Setup

### 1. Clone the Repository

git clone [https://github.com/Adepuharshavardhan2001/RAG-DOC-QA.git](https://github.com/Adepuharshavardhan2001/RAG-DOC-QA.git)
cd RAG-DOC-QA
```

### 2. Create Virtual Environment & Install Dependencies

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
```

### 3. Download NLTK Corpora

python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"


### 4. Configure `.env`
Create a `.env` file in the project root:

SECRET_KEY=your-django-secret-key
DEBUG=True
ALLOWED_HOSTS=127.0.0.1,localhost
GROQ_API_KEY=your-groq-api-key


### 5. Initialize Database & Run Server

python manage.py collectstatic --no-input
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```
Open `http://127.0.0.1:8000` in your browser.

---

## End-to-End AWS EC2 Production Deployment

Complete step-by-step setup used to deploy this application on an **AWS EC2 `t3.small` (2 vCPU, 2 GB RAM)** instance running **Ubuntu 24.04 LTS**:

### 1. EC2 Instance & Security Group Configuration
- **AMI:** Ubuntu Server 24.04 LTS (64-bit x86)
- **Instance Type:** `t3.small` (2 GB RAM)
- **Inbound Security Group Rules:**
  - `SSH (TCP 22)` — Your IP
  - `Custom TCP (TCP 8000)` — `0.0.0.0/0` (Application access)

### 2. Configure 2 GB Swap Space (Prevents OOM During Model Loading)

sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

### 3. Install System Packages & Clone Project

sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv git
git clone [https://github.com/Adepuharshavardhan2001/RAG-DOC-QA.git](https://github.com/Adepuharshavardhan2001/RAG-DOC-QA.git)
cd RAG-DOC-QA


### 4. Set Up Python Environment & CPU-Only PyTorch

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt


### 5. Configure NLTK Data with Secure Permissions
Newer versions of `nltk` reject corpora directories that have group/other write permissions (`g+w` / `o+w`):

chmod -R go-w /home/ubuntu/RAG-DOC-QA/venv/lib/python3.12/site-packages/llama_index/core/_static/nltk_cache
mkdir -p /home/ubuntu/nltk_data
chmod -R go-w /home/ubuntu/nltk_data
python -c "import nltk; nltk.download('stopwords', download_dir='/home/ubuntu/nltk_data', force=True); nltk.download('punkt_tab', download_dir='/home/ubuntu/nltk_data', force=True)"
```

### 6. Configure Production Environment Variables

cat << 'EOF' > /home/ubuntu/RAG-DOC-QA/.env
SECRET_KEY=your-production-secret-key
DEBUG=False
ALLOWED_HOSTS=16.176.166.127,127.0.0.1,localhost
GROQ_API_KEY=your-groq-api-key
EOF

### 7. Run Static Collection, Migrations & Create Admin User

python manage.py collectstatic --no-input
python manage.py migrate
python manage.py createsuperuser


### 8. Configure Persistent `systemd` Service with Gunicorn
Using `--workers 1` ensures only a single copy of the embedding and cross-encoder models is loaded into RAM, while `--timeout 120` accommodates cold-start model loading:


sudo tee /etc/systemd/system/rag-doc-qa.service > /dev/null << 'EOF'
[Unit]
Description=RAG-DOC-QA Gunicorn Service
After=network.target

[Service]
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/RAG-DOC-QA
EnvironmentFile=/home/ubuntu/RAG-DOC-QA/.env
ExecStart=/home/ubuntu/RAG-DOC-QA/venv/bin/gunicorn core.wsgi:application --bind 0.0.0.0:8000 --workers 1 --timeout 120
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now rag-doc-qa
sudo systemctl status rag-doc-qa
```

---

## Operations & Maintenance

- **Check Service Status:**
  
  sudo systemctl status rag-doc-qa
  
- **Stream Live Application Logs:**
  
  sudo journalctl -u rag-doc-qa -f
  
- **Deploy Latest Changes from GitHub:**
  
  cd ~/RAG-DOC-QA && git pull && source venv/bin/activate && python manage.py collectstatic --no-input && python manage.py migrate && sudo systemctl restart rag-doc-qa
  
- **Run Evaluation Benchmark:**
  
  cd ~/RAG-DOC-QA && source venv/bin/activate && python run_eval.py
  
