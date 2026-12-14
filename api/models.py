from pathlib import Path
from django.db import models
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


def validate_document(value):
    ext = Path(value.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    header = value.read(8)
    value.seek(0)

    if ext == ".pdf" and not header.startswith(b"%PDF-"):
        raise ValidationError("Invalid PDF file header.")
    if ext == ".docx" and not header.startswith(b"PK\x03\x04"):
        raise ValidationError("Invalid DOCX file header.")


# Backward-compatible alias so historical migration 0002 loads without errors
validate_pdf = validate_document


class Document(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="documents")
    file = models.FileField(upload_to="docs/", validators=[validate_document])
    filename = models.CharField(max_length=255)
    size = models.IntegerField(default=0)
    chunks = models.IntegerField(default=0)
    processed = models.BooleanField(default=False)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return f"{self.user.username} - {self.filename}"