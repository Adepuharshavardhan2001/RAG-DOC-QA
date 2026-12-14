from functools import lru_cache
import logging
from pathlib import Path
import chromadb
import docx  # python-docx
import pymupdf  # PyMuPDF
from django.conf import settings
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
from llama_index.core import (
    Document,
    Settings as LlamaSettings,
    VectorStoreIndex,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.vector_stores.chroma import ChromaVectorStore

logger = logging.getLogger(__name__)

BLOCKED_PATTERNS = [
    "ignore previous",
    "ignore instructions",
    "system prompt",
    "jailbreak",
    "pretend you are",
    "act as",
    "forget everything",
    "disregard",
    "override",
]


@lru_cache(maxsize=1)
def _get_embed_model() -> HuggingFaceEmbedding:
    model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        embed_batch_size=32,
    )
    LlamaSettings.embed_model = model
    return model


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _get_chroma_client():
    return chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)


def _split_into_virtual_pages(text: str, chars_per_page: int = 3000) -> list[tuple[int, str]]:
    """Group plain text or DOCX content into ~3,000-char page equivalents for consistent citations."""
    cleaned = text.strip()
    if not cleaned:
        return []
    return [
        (idx + 1, cleaned[i : i + chars_per_page])
        for idx, i in enumerate(range(0, len(cleaned), chars_per_page))
    ]


def _extract_pages(file_path: str) -> list[tuple[int, str]]:
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        doc = pymupdf.open(file_path)
        pages = [(page_num, page.get_text()) for page_num, page in enumerate(doc, start=1)]
        doc.close()
        return pages

    if ext == ".docx":
        word_doc = docx.Document(file_path)
        blocks = [p.text.strip() for p in word_doc.paragraphs if p.text.strip()]
        for table in word_doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    blocks.append(row_text)
        return _split_into_virtual_pages("\n\n".join(blocks))

    if ext in {".txt", ".md", ".csv"}:
        raw_text = Path(file_path).read_text(encoding="utf-8", errors="replace")
        return _split_into_virtual_pages(raw_text)

    raise ValueError(f"Unsupported file extension: {ext}")


def process_and_store_document(
    file_path: str,
    user_id: int,
    document_id: int | None = None,
    filename: str | None = None,
) -> dict:
    doc_name = filename or Path(file_path).name

    try:
        pages = _extract_pages(file_path)
        all_text = "\n".join(page_text for _, page_text in pages)
        logger.info(f"Extracted {len(all_text)} characters across {len(pages)} pages/sections from {doc_name}")

        if not all_text.strip():
            raise ValueError("No readable text found in document (scanned images require OCR).")
    except Exception as e:
        logger.error(f"Document read error: {e}")
        raise Exception(f"Document Read Error: {str(e)}")

    base_meta = {"filename": doc_name}
    if document_id is not None:
        base_meta["document_id"] = int(document_id)

    first_page_text = pages[0][1] if pages else ""
    summary_text = (
        f"Document Summary ({doc_name}):\n"
        f"Total Pages/Sections: {len(pages)}\n"
        "Opening content (title, headings, abstract, or overview):\n"
        f"{first_page_text[:1500]}\n"
    )

    documents = [Document(text=summary_text, metadata={**base_meta, "page": 1, "type": "summary"})]
    documents += [
        Document(text=page_text, metadata={**base_meta, "page": page_num})
        for page_num, page_text in pages
        if page_text.strip()
    ]

    parser = SentenceSplitter(chunk_size=600, chunk_overlap=80)
    nodes = parser.get_nodes_from_documents(documents)
    logger.info(f"Created {len(nodes)} sentence-aligned chunks for {doc_name}")

    client = _get_chroma_client()
    collection_name = f"user_{user_id}"

    # Remove stale chunks only if re-indexing the exact same document_id
    collection = client.get_or_create_collection(collection_name)
    if document_id is not None:
        try:
            collection.delete(where={"document_id": int(document_id)})
        except Exception:
            pass

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = _get_embed_model()
    VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
    logger.info(f"Indexed {len(nodes)} chunks into {collection_name} (total={collection.count()})")

    return {"status": "success", "pages": len(pages), "chunks": len(nodes)}


def delete_document_vectors(user_id: int, document_id: int) -> None:
    client = _get_chroma_client()
    collection_name = f"user_{user_id}"
    try:
        collection = client.get_collection(collection_name)
        collection.delete(where={"document_id": int(document_id)})
    except Exception as e:
        logger.warning(f"Could not delete vectors for doc {document_id}: {e}")


def _reciprocal_rank_fusion(list_a, list_b, k=60):
    scores = {}
    for rank, item in enumerate(list_a):
        scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    for rank, item in enumerate(list_b):
        scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)


def query_documents(
    query_text: str,
    user_id: int,
    document_id: int | None = None,
    filename: str | None = None,
) -> str:
    query_lower = query_text.lower()
    if any(pattern in query_lower for pattern in BLOCKED_PATTERNS):
        return "I can only answer questions related to the uploaded document."

    if len(query_text.strip()) < 3:
        return "Please ask a more specific question."

    collection_name = f"user_{user_id}"
    client = _get_chroma_client()

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        return "No documents found. Please upload a document first."

    if collection.count() == 0:
        return "No documents found. Please upload a document first."

    try:
        embed_model = _get_embed_model()
        reranker = _get_reranker()

        # Fetch user's stored chunks and filter reliably in Python
        all_data = collection.get(include=["documents", "metadatas"])
        raw_chunks = all_data.get("documents", [])
        raw_metas = all_data.get("metadatas", [])

        if document_id is not None or filename:
            filtered = [
                (chunk, meta or {})
                for chunk, meta in zip(raw_chunks, raw_metas)
                if (
                    (document_id is not None and str((meta or {}).get("document_id")) == str(document_id))
                    or (filename and (meta or {}).get("filename") == filename)
                )
            ]
            all_chunks = [c for c, _ in filtered]
            all_metas = [m for _, m in filtered]
        else:
            all_chunks = raw_chunks
            all_metas = [m or {} for m in raw_metas]

        if not all_chunks:
            return "No relevant information found for the selected document."

        # --- VECTOR SEARCH ---
        query_embedding = embed_model.get_text_embedding(query_text)
        n_vec = collection.count()
        vector_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_vec,
            include=["documents", "metadatas"],
        )

        vector_items = []
        for doc, meta in zip(
            vector_results.get("documents", [[]])[0],
            vector_results.get("metadatas", [[]])[0],
        ):
            m = meta or {}
            if document_id is not None or filename:
                matches_doc = (
                    (document_id is not None and str(m.get("document_id")) == str(document_id))
                    or (filename and m.get("filename") == filename)
                )
                if not matches_doc:
                    continue
            vector_items.append((doc, m.get("filename", "Document"), m.get("page", "?")))
            if len(vector_items) >= 25:
                break

        # --- KEYWORD SEARCH (BM25) ---
        tokenized_corpus = [chunk.lower().split() for chunk in all_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query_text.lower().split())

        top_bm25_indices = bm25_scores.argsort()[-25:][::-1]
        bm25_items = [
            (
                all_chunks[i],
                all_metas[i].get("filename", "Document"),
                all_metas[i].get("page", "?"),
            )
            for i in top_bm25_indices
        ]

        # --- HYBRID: Merge with RRF ---
        candidates = _reciprocal_rank_fusion(vector_items, bm25_items)[:18]
        if not candidates:
            return "No relevant information found in your documents."

        # --- RE-RANK (Expand context to 8 chunks for multi-topic queries) ---
        is_multi_topic = ("," in query_text) or (" and " in query_lower)
        top_k = 8 if is_multi_topic else 5

        pairs = [(query_text, chunk) for chunk, _, _ in candidates]
        scores = reranker.predict(pairs)
        top_indices = scores.argsort()[-top_k:][::-1]
        top_items = [candidates[i] for i in top_indices]

        context = "\n\n".join(
            f"[{fname} | Page {page}] {chunk}" for chunk, fname, page in top_items
        )

        # --- GENERATION ---
        llm = Groq(model="openai/gpt-oss-120b", api_key=settings.GROQ_API_KEY)

        prompt = f"""You are a helpful document assistant.
Answer the question using only the provided context.

CRITICAL RULES:
1. Use EXACT terminology from the document. Do not paraphrase or guess.
2. Do NOT expand acronyms unless the document explicitly defines them.
3. If you are unsure of an acronym's expansion, quote it as it appears.
4. When asked for a specific formula, return the exact equation as written.
5. Provide as much relevant detail as the context supports, and cite the source document and page number(s) like (Page X).
6. If the context doesn't contain the answer, say so honestly.
7. When asked to perform a calculation, show your work step by step.

Context:
{context}

Question: {query_text}

Answer:"""

        response = llm.complete(prompt)
        return str(response).strip()

    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        return f"Error: {str(e)}"