from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from app.chunking import split_documents
from app.document_manager import DocumentManagementError, save_pdf_file
from app.embeddings import create_embeddings
from app.pdf_reader import extract_pdf
from app.rag_pipeline import NOT_FOUND_ANSWER, answer_question, retrieve_context
from app.vector_store import add_documents, create_vector_store
from tests.pdf_fixtures import create_text_pdf


class DocumentAssistantEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.documents_directory = self.root / "documents"
        self.vector_store = create_vector_store(
            create_embeddings(),
            self.root / "chroma_db",
        )
        self.addCleanup(self.vector_store._client.close)
        self.model = Mock()
        self.model.invoke.return_value = AIMessage(content="Project Cedar launched in 2024.")

    def _process_pdf(self, filename: str, text: str) -> None:
        content = create_text_pdf([text])
        pdf_path = save_pdf_file(filename, content, self.documents_directory)
        page_documents = extract_pdf(pdf_path)
        chunks = split_documents(page_documents)
        add_documents(self.vector_store, chunks)

    def test_answers_question_using_one_of_multiple_processed_pdfs(self) -> None:
        self._process_pdf(
            "project.pdf",
            "Project Cedar launched in 2024. It helps teams organize research.",
        )
        self._process_pdf(
            "handbook.pdf",
            "The office handbook explains meeting rooms and visitor check-in.",
        )

        retrieval = retrieve_context(self.vector_store, "When did Project Cedar launch?")
        answer = answer_question(
            "When did Project Cedar launch?",
            retrieval,
            model=self.model,
        )

        self.assertEqual(answer, "Project Cedar launched in 2024.")
        self.assertEqual(len(retrieval.documents), 1)
        self.assertEqual(retrieval.documents[0].metadata, {"source": "project.pdf", "page": 1})
        self.assertIn("Project Cedar launched in 2024.", retrieval.context)

    def test_unrelated_question_returns_not_found_without_calling_model(self) -> None:
        self._process_pdf(
            "project.pdf",
            "Project Cedar launched in 2024. It helps teams organize research.",
        )
        self._process_pdf(
            "handbook.pdf",
            "The office handbook explains meeting rooms and visitor check-in.",
        )

        retrieval = retrieve_context(self.vector_store, "How do I bake a chocolate cake?")
        answer = answer_question("How do I bake a chocolate cake?", retrieval, model=self.model)

        self.assertEqual(answer, NOT_FOUND_ANSWER)
        self.model.invoke.assert_not_called()

    def test_invalid_upload_is_rejected_before_it_is_saved(self) -> None:
        with self.assertRaises(DocumentManagementError):
            save_pdf_file("invalid.pdf", b"not a PDF", self.documents_directory)

        self.assertFalse((self.documents_directory / "invalid.pdf").exists())


if __name__ == "__main__":
    unittest.main()
