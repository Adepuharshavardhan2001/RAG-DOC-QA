import os
import logging
from pathlib import Path
from django.core.exceptions import ValidationError
from django.core.files.storage import default_storage
from django.conf import settings
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Document, validate_document
from .rag_engine import (
    process_and_store_document,
    query_documents,
    delete_document_vectors,
)

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 50


class UploadPDFView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        file_obj = request.FILES.get("file")

        if not file_obj:
            return Response({"error": "No file provided"}, status=status.HTTP_400_BAD_REQUEST)

        if file_obj.size > MAX_FILE_SIZE_MB * 1024 * 1024:
            return Response(
                {"error": f"File size must be under {MAX_FILE_SIZE_MB}MB"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            validate_document(file_obj)
        except ValidationError as exc:
            return Response({"error": exc.message}, status=status.HTTP_400_BAD_REQUEST)

        safe_name = os.path.basename(file_obj.name)
        save_path = Path(settings.MEDIA_ROOT) / "docs"
        save_path.mkdir(parents=True, exist_ok=True)

        file_name = default_storage.save(f"docs/{safe_name}", file_obj)
        file_path = str(Path(settings.MEDIA_ROOT) / file_name)

        doc = Document.objects.create(
            user=request.user,
            file=file_name,
            filename=safe_name,
            size=file_obj.size,
        )

        try:
            result = process_and_store_document(
                file_path,
                request.user.id,
                document_id=doc.id,
                filename=safe_name,
            )
            doc.chunks = result["chunks"]
            doc.processed = True
            doc.save(update_fields=["chunks", "processed"])

            logger.info(
                f"Document processed: user={request.user.id}, doc_id={doc.id}, "
                f"pages={result['pages']}, chunks={result['chunks']}"
            )
            return Response(
                {
                    "message": (
                        f"Uploaded and indexed {safe_name} "
                        f"({result['pages']} pages/sections, {result['chunks']} chunks)."
                    ),
                    "id": doc.id,
                    "filename": safe_name,
                    "pages": result["pages"],
                    "chunks": result["chunks"],
                },
                status=status.HTTP_201_CREATED,
            )
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            doc.delete()
            logger.error(f"Processing failed: {e}", exc_info=True)
            return Response({"error": f"Processing failed: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class DocumentListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        docs = Document.objects.filter(user=request.user, processed=True)
        data = [
            {
                "id": d.id,
                "filename": d.filename,
                "size": d.size,
                "chunks": d.chunks,
                "uploaded_at": d.uploaded_at.isoformat(),
            }
            for d in docs
        ]
        return Response({"documents": data}, status=status.HTTP_200_OK)


class DocumentDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def delete(self, request, doc_id):
        doc = get_object_or_404(Document, id=doc_id, user=request.user)
        delete_document_vectors(request.user.id, doc.id)

        if doc.file and os.path.exists(doc.file.path):
            os.remove(doc.file.path)

        filename = doc.filename
        doc.delete()
        return Response({"message": f"Deleted {filename}."}, status=status.HTTP_200_OK)


class QueryPDFView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        question = request.data.get("question", "").strip()
        raw_doc_id = request.data.get("document_id")

        if not question:
            return Response({"error": "Question is required"}, status=status.HTTP_400_BAD_REQUEST)

        if len(question) > 500:
            return Response({"error": "Question must be under 500 characters"}, status=status.HTTP_400_BAD_REQUEST)

        document_id = None
        filename = None
        if raw_doc_id not in (None, "", "all"):
            try:
                document_id = int(raw_doc_id)
            except (TypeError, ValueError):
                return Response({"error": "Invalid document_id"}, status=status.HTTP_400_BAD_REQUEST)

            doc = Document.objects.filter(id=document_id, user=request.user).first()
            if not doc:
                return Response({"error": "Document not found"}, status=status.HTTP_404_NOT_FOUND)
            filename = doc.filename

        try:
            answer = query_documents(question, request.user.id, document_id=document_id, filename=filename)
            logger.info(f"Query answered for user {request.user.id} (doc={document_id})")
            return Response({"answer": answer}, status=status.HTTP_200_OK)
        except Exception as e:
            logger.error(f"Query failed: {e}", exc_info=True)
            return Response({"error": "Query processing failed."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)