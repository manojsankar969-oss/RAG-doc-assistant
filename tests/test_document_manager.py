from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.document_manager import (
    DocumentManagementError,
    list_pdf_files,
    remove_pdf_file,
    save_pdf_file,
)
from app.vector_store import add_documents, create_vector_store, search_documents


class DocumentManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.documents_directory = self.root / "documents"
        self.vector_store = create_vector_store(
            FakeEmbeddings(size=8),
            self.root / "chroma_db",
        )
        self.addCleanup(self.vector_store._client.close)

    def test_saves_and_lists_pdf_files(self) -> None:
        saved_path = save_pdf_file(
            "report.pdf",
            b"%PDF-1.4 sample data",
            self.documents_directory,
        )

        self.assertEqual(saved_path, self.documents_directory / "report.pdf")
        self.assertEqual(saved_path.read_bytes(), b"%PDF-1.4 sample data")
        self.assertEqual(list_pdf_files(self.documents_directory), [saved_path])

    def test_rejects_non_pdf_extension(self) -> None:
        with self.assertRaisesRegex(DocumentManagementError, "must be a PDF"):
            save_pdf_file("notes.txt", b"%PDF-1.4 data", self.documents_directory)

    def test_rejects_non_pdf_content(self) -> None:
        with self.assertRaisesRegex(DocumentManagementError, "valid PDF"):
            save_pdf_file("notes.pdf", b"not a PDF", self.documents_directory)

    def test_rejects_path_traversal_filename(self) -> None:
        with self.assertRaisesRegex(DocumentManagementError, "filename"):
            save_pdf_file("..\\outside.pdf", b"%PDF-1.4 data", self.documents_directory)

    def test_rejects_windows_reserved_filename(self) -> None:
        with self.assertRaisesRegex(DocumentManagementError, "reserved"):
            save_pdf_file("CON.pdf", b"%PDF-1.4 data", self.documents_directory)

    def test_rejects_a_different_case_duplicate_filename(self) -> None:
        save_pdf_file("Report.pdf", b"%PDF-1.4 data", self.documents_directory)

        with self.assertRaisesRegex(DocumentManagementError, "case-insensitive"):
            save_pdf_file("report.pdf", b"%PDF-1.4 newer data", self.documents_directory)

        saved = list_pdf_files(self.documents_directory)
        self.assertEqual([path.name for path in saved], ["Report.pdf"])
        self.assertEqual(saved[0].read_bytes(), b"%PDF-1.4 data")

    def test_rejects_a_file_larger_than_the_configured_limit(self) -> None:
        with patch("app.document_manager.MAX_UPLOAD_SIZE_BYTES", 10):
            with self.assertRaisesRegex(DocumentManagementError, "larger"):
                save_pdf_file(
                    "large.pdf",
                    b"%PDF-1.4 this is too large",
                    self.documents_directory,
                )

    def test_same_filename_can_replace_an_existing_file(self) -> None:
        save_pdf_file("report.pdf", b"%PDF-1.4 old", self.documents_directory)
        saved_path = save_pdf_file(
            "report.pdf",
            b"%PDF-1.4 new",
            self.documents_directory,
        )

        self.assertEqual(saved_path.read_bytes(), b"%PDF-1.4 new")

    def test_removes_pdf_and_its_indexed_chunks(self) -> None:
        saved_path = save_pdf_file(
            "report.pdf",
            b"%PDF-1.4 sample data",
            self.documents_directory,
        )
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="A useful excerpt.",
                    metadata={"source": "report.pdf", "page": 1},
                )
            ],
        )

        remove_pdf_file("report.pdf", self.documents_directory, self.vector_store)

        self.assertFalse(saved_path.exists())
        self.assertEqual(self.vector_store.get(where={"source": "report.pdf"})["ids"], [])

    def test_removal_cleans_index_when_file_is_already_missing(self) -> None:
        saved_path = save_pdf_file(
            "report.pdf",
            b"%PDF-1.4 sample data",
            self.documents_directory,
        )
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="A useful excerpt.",
                    metadata={"source": "report.pdf", "page": 1},
                )
            ],
        )
        saved_path.unlink()

        remove_pdf_file("report.pdf", self.documents_directory, self.vector_store)

        self.assertEqual(self.vector_store.get(where={"source": "report.pdf"})["ids"], [])

    def test_removal_accepts_a_different_filename_case(self) -> None:
        saved_path = save_pdf_file(
            "Report.pdf",
            b"%PDF-1.4 sample data",
            self.documents_directory,
        )
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="A useful excerpt.",
                    metadata={"source": "Report.pdf", "page": 1},
                )
            ],
        )

        remove_pdf_file("report.pdf", self.documents_directory, self.vector_store)

        self.assertFalse(saved_path.exists())
        self.assertEqual(search_documents(self.vector_store, "useful", k=1), [])


if __name__ == "__main__":
    unittest.main()
