from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag_pipeline import retrieve_context
from app.vector_store import add_documents, create_vector_store


class KeywordEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.keywords = ("cats", "recipes", "finance")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        words = text.lower().split()
        return [float(words.count(keyword)) for keyword in self.keywords]


class RetrieveContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        persist_directory = Path(self.temporary_directory.name) / "chroma_db"
        self.vector_store = create_vector_store(KeywordEmbeddings(), persist_directory)
        self.addCleanup(self.vector_store._client.close)
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Cats enjoy sunny windows.",
                    metadata={"source": "pets.pdf", "page": 2},
                ),
                Document(
                    page_content="Recipes combine flour and water.",
                    metadata={"source": "cooking.pdf", "page": 4},
                ),
            ],
        )

    def test_returns_relevant_documents_and_citation_labelled_context(self) -> None:
        result = retrieve_context(self.vector_store, "cats", k=2, score_threshold=0.3)

        self.assertEqual(len(result.documents), 1)
        self.assertEqual(result.documents[0].metadata, {"source": "pets.pdf", "page": 2})
        self.assertEqual(result.context, "Source: pets.pdf (page 2)\nCats enjoy sunny windows.")
        self.assertEqual(len(result.scores), 1)
        self.assertGreaterEqual(result.scores[0], 0.3)
        self.assertLessEqual(result.scores[0], 1.0)

    def test_returns_empty_context_when_no_chunks_meet_threshold(self) -> None:
        result = retrieve_context(self.vector_store, "finance", score_threshold=0.3)

        self.assertEqual(result.documents, [])
        self.assertEqual(result.context, "")

    def test_rejects_empty_question(self) -> None:
        with self.assertRaisesRegex(ValueError, "question"):
            retrieve_context(self.vector_store, "  ")

    def test_rejects_threshold_outside_zero_to_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "score_threshold"):
            retrieve_context(self.vector_store, "cats", score_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
