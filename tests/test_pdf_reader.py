from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.pdf_reader import PDFProcessingError, extract_pdf
from pypdf import PdfWriter
from tests.pdf_fixtures import create_text_pdf


class ExtractPdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.pdf_path = Path(self.temporary_directory.name) / "sample.pdf"

    def test_extracts_text_with_filename_and_original_page_numbers(self) -> None:
        self.pdf_path.write_bytes(create_text_pdf(["First page text", "   ", "Third page text"]))

        documents = extract_pdf(self.pdf_path)

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].page_content, "First page text")
        self.assertEqual(documents[0].metadata, {"source": "sample.pdf", "page": 1})
        self.assertEqual(documents[1].page_content, "Third page text")
        self.assertEqual(documents[1].metadata, {"source": "sample.pdf", "page": 3})

    def test_rejects_missing_file(self) -> None:
        with self.assertRaisesRegex(PDFProcessingError, "not found"):
            extract_pdf(self.pdf_path)

    def test_rejects_non_pdf_extension(self) -> None:
        text_path = self.pdf_path.with_suffix(".txt")
        text_path.write_text("not a PDF", encoding="utf-8")

        with self.assertRaisesRegex(PDFProcessingError, "must be a PDF"):
            extract_pdf(text_path)

    def test_rejects_unreadable_pdf(self) -> None:
        self.pdf_path.write_bytes(b"not a PDF")

        with self.assertRaises(PDFProcessingError):
            extract_pdf(self.pdf_path)

    def test_rejects_pdf_with_no_extractable_text(self) -> None:
        self.pdf_path.write_bytes(create_text_pdf([""]))

        with self.assertRaisesRegex(PDFProcessingError, "No extractable text"):
            extract_pdf(self.pdf_path)

    def test_rejects_encrypted_pdf(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=100)
        writer.encrypt("password")
        with self.pdf_path.open("wb") as pdf_file:
            writer.write(pdf_file)

        with self.assertRaisesRegex(PDFProcessingError, "encrypted"):
            extract_pdf(self.pdf_path)

    def test_rejects_pdf_over_the_page_limit(self) -> None:
        self.pdf_path.write_bytes(create_text_pdf(["Page one", "Page two"]))

        with patch("app.pdf_reader.MAX_PDF_PAGES", 1):
            with self.assertRaisesRegex(PDFProcessingError, "page limit"):
                extract_pdf(self.pdf_path)

    def test_wraps_unexpected_parser_errors(self) -> None:
        self.pdf_path.write_bytes(create_text_pdf(["Page one"]))

        with patch("app.pdf_reader.PdfReader", side_effect=ValueError("parser bug")):
            with self.assertRaisesRegex(PDFProcessingError, "Unable to process PDF"):
                extract_pdf(self.pdf_path)


if __name__ == "__main__":
    unittest.main()
