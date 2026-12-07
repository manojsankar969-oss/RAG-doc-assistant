import unittest

from langchain_core.documents import Document

from app.chunking import split_documents


class SplitDocumentsTests(unittest.TestCase):
    def test_splits_text_with_overlap_and_preserves_metadata(self) -> None:
        document = Document(
            page_content="abcdefghij",
            metadata={"source": "report.pdf", "page": 2},
        )

        chunks = split_documents([document], chunk_size=6, chunk_overlap=2)

        self.assertEqual([chunk.page_content for chunk in chunks], ["abcdef", "efghij"])
        self.assertEqual(
            [chunk.metadata for chunk in chunks],
            [{"source": "report.pdf", "page": 2}, {"source": "report.pdf", "page": 2}],
        )

    def test_does_not_combine_text_from_separate_pages(self) -> None:
        documents = [
            Document(page_content="page one", metadata={"source": "report.pdf", "page": 1}),
            Document(page_content="page two", metadata={"source": "report.pdf", "page": 2}),
        ]

        chunks = split_documents(documents, chunk_size=100, chunk_overlap=0)

        self.assertEqual([chunk.page_content for chunk in chunks], ["page one", "page two"])
        self.assertEqual([chunk.metadata["page"] for chunk in chunks], [1, 2])

    def test_returns_no_chunks_for_empty_input(self) -> None:
        self.assertEqual(split_documents([]), [])

    def test_rejects_non_positive_chunk_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            split_documents([], chunk_size=0)

    def test_rejects_negative_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            split_documents([], chunk_overlap=-1)

    def test_rejects_overlap_equal_to_chunk_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
            split_documents([], chunk_size=5, chunk_overlap=5)


if __name__ == "__main__":
    unittest.main()
