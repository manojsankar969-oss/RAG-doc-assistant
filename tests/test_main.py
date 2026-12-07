from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from app.main import _process_uploaded_pdf
from app.vector_store import VectorStoreError


def tearDownModule() -> None:
    """Close Streamlit's module-level test temporary directory explicitly."""
    from streamlit.testing.v1 import app_test

    app_test.TMP_DIR.cleanup()


class StreamlitAppTests(unittest.TestCase):
    def test_main_entrypoint_resolves_project_imports_from_app_script_directory(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        script = f"""
import runpy
import sys
from pathlib import Path

project_root = Path({str(project_root)!r})
sys.path = [str(project_root / "app")] + [
    entry for entry in sys.path
    if Path(entry or ".").resolve() != project_root
]
runpy.run_path(str(project_root / "app" / "main.py"), run_name="streamlit_entry")
import app.chunking
assert Path(app.chunking.__file__).resolve() == project_root / "app" / "chunking.py"
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=project_root / "app",
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_app_renders_document_controls_and_chat_without_api_request(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"

        app = AppTest.from_file(str(app_path)).run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "AI Document Assistant")
        self.assertEqual(app.file_uploader[0].label, "Upload PDF documents")
        self.assertTrue(app.file_uploader[0].accept_multiple_files)
        self.assertEqual(app.chat_input[0].placeholder, "Ask a question about your PDFs...")

    def test_clear_chat_removes_history(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
        app = AppTest.from_file(str(app_path)).run()
        app.session_state["chat_history"] = [
            {"question": "Old question", "answer": "Old answer", "sources": []}
        ]
        app.run()

        app.button(key="clear_chat").click().run()

        self.assertEqual(app.session_state["chat_history"], [])
        self.assertTrue(any(button.key == "process_documents" for button in app.button))

    def test_failed_indexing_removes_a_new_pdf(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            documents_directory = Path(temporary_directory) / "documents"
            documents_directory.mkdir()
            chunk = Document(
                page_content="Useful content.",
                metadata={"source": "new.pdf", "page": 1},
            )

            with (
                patch("app.main.DOCUMENTS_DIRECTORY", documents_directory),
                patch("app.main.extract_pdf", return_value=[chunk]),
                patch("app.main.split_documents", return_value=[chunk]),
                patch("app.main.get_vector_store", return_value=Mock()),
                patch(
                    "app.main.add_documents",
                    side_effect=VectorStoreError("index unavailable"),
                ),
                patch("app.main.delete_documents_by_source") as cleanup,
            ):
                with self.assertRaisesRegex(VectorStoreError, "index unavailable"):
                    _process_uploaded_pdf("new.pdf", b"%PDF-1.4 data")

            self.assertFalse((documents_directory / "new.pdf").exists())
            cleanup.assert_called_once()

    def test_failed_indexing_restores_the_previous_pdf(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            documents_directory = Path(temporary_directory) / "documents"
            documents_directory.mkdir()
            destination = documents_directory / "report.pdf"
            destination.write_bytes(b"%PDF-1.4 previous data")
            chunk = Document(
                page_content="Replacement content.",
                metadata={"source": "report.pdf", "page": 1},
            )

            with (
                patch("app.main.DOCUMENTS_DIRECTORY", documents_directory),
                patch("app.main.extract_pdf", return_value=[chunk]),
                patch("app.main.split_documents", return_value=[chunk]),
                patch("app.main.get_vector_store", return_value=Mock()),
                patch(
                    "app.main.add_documents",
                    side_effect=VectorStoreError("index unavailable"),
                ),
            ):
                with self.assertRaisesRegex(VectorStoreError, "index unavailable"):
                    _process_uploaded_pdf("report.pdf", b"%PDF-1.4 replacement data")

            self.assertEqual(destination.read_bytes(), b"%PDF-1.4 previous data")


if __name__ == "__main__":
    unittest.main()
