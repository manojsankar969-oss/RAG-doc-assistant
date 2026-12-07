from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import MAX_PDF_PAGES


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


def extract_pdf(pdf_path: str | Path) -> list[Document]:
    """Extract non-empty PDF pages as LangChain documents with source metadata."""
    path = Path(pdf_path)

    if path.suffix.lower() != ".pdf":
        raise PDFProcessingError(f"'{path.name}' must be a PDF file.")
    if not path.is_file():
        raise PDFProcessingError(f"PDF file not found: '{path.name}'.")

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PDFProcessingError(f"PDF '{path.name}' is encrypted and cannot be read.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise PDFProcessingError(
                f"PDF '{path.name}' has more than the {MAX_PDF_PAGES}-page limit."
            )

        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    Document(
                        page_content=text.strip(),
                        metadata={"source": path.name, "page": page_number},
                    )
                )
    except PDFProcessingError:
        raise
    except PdfReadError as error:
        raise PDFProcessingError(f"Unable to read PDF '{path.name}'.") from error
    except OSError as error:
        raise PDFProcessingError(f"Unable to access PDF '{path.name}'.") from error
    except Exception as error:
        raise PDFProcessingError(f"Unable to process PDF '{path.name}'.") from error

    if not documents:
        raise PDFProcessingError(f"No extractable text found in PDF '{path.name}'.")

    return documents
