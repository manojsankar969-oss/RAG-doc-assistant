from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.vector_store import (
    COLLECTION_NAME,
    VectorStoreConfigurationError,
    VectorStoreError,
    add_documents,
    create_vector_store,
    delete_documents_by_source,
    search_documents,
)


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


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.persist_directory = Path(self.temporary_directory.name) / "chroma_db"
        self.embeddings = KeywordEmbeddings()
        self.vector_store = create_vector_store(self.embeddings, self.persist_directory)
        self.addCleanup(self.vector_store._client.close)

    def test_persists_documents_and_retrieves_relevant_page(self) -> None:
        documents = [
            Document(
                page_content="Cats enjoy sunny windows.",
                metadata={"source": "pets.pdf", "page": 2},
            ),
            Document(
                page_content="Recipes combine flour and water.",
                metadata={"source": "cooking.pdf", "page": 4},
            ),
        ]
        add_documents(self.vector_store, documents)

        reopened_store = create_vector_store(self.embeddings, self.persist_directory)
        self.addCleanup(reopened_store._client.close)
        results = search_documents(reopened_store, "cats", k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].metadata, {"source": "pets.pdf", "page": 2})
        self.assertNotIn("source_key", results[0].metadata)

    def test_replaces_existing_chunks_for_same_source(self) -> None:
        add_documents(
            self.vector_store,
            [Document(page_content="Cats like naps.", metadata={"source": "pets.pdf", "page": 1})],
        )
        add_documents(
            self.vector_store,
            [Document(page_content="Cats like sunny windows.", metadata={"source": "pets.pdf", "page": 2})],
        )

        stored = self.vector_store.get(where={"source": "pets.pdf"})

        self.assertEqual(len(stored["ids"]), 1)
        self.assertEqual(stored["metadatas"][0]["page"], 2)

    def test_requires_source_metadata(self) -> None:
        with self.assertRaisesRegex(ValueError, "source"):
            add_documents(
                self.vector_store,
                [Document(page_content="Missing a source", metadata={"page": 1})],
            )

    def test_same_chunk_uploaded_twice_does_not_create_duplicates(self) -> None:
        document = Document(
            page_content="Cats like naps.",
            metadata={"source": "pets.pdf", "page": 1},
        )

        add_documents(self.vector_store, [document])
        add_documents(self.vector_store, [document])

        stored = self.vector_store.get(where={"source": "pets.pdf"})
        self.assertEqual(len(stored["ids"]), 1)

    def test_matches_source_case_insensitively_when_replacing(self) -> None:
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Old uppercase filename content.",
                    metadata={"source": "Report.pdf", "page": 1},
                )
            ],
        )
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="New lowercase filename content.",
                    metadata={"source": "report.pdf", "page": 1},
                )
            ],
        )

        stored = self.vector_store.get(include=["metadatas", "documents"])
        self.assertEqual(len(stored["ids"]), 1)
        self.assertEqual(stored["metadatas"][0]["source_key"], "report.pdf")
        self.assertEqual(stored["documents"][0], "New lowercase filename content.")

    def test_deletes_legacy_chunks_with_different_case(self) -> None:
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Old content.",
                    metadata={"source": "Report.pdf", "page": 1},
                )
            ],
        )

        deleted = delete_documents_by_source(self.vector_store, "report.pdf")

        self.assertEqual(deleted, 1)
        self.assertEqual(self.vector_store.get()["ids"], [])

    def test_deletes_all_legacy_case_variants_without_source_keys(self) -> None:
        self.vector_store._collection.upsert(
            ids=["legacy-upper", "legacy-lower"],
            embeddings=[self.embeddings.embed_query("cats"), self.embeddings.embed_query("cats")],
            metadatas=[
                {"source": "Report.pdf", "page": 1},
                {"source": "report.pdf", "page": 2},
            ],
            documents=["Upper legacy content.", "Lower legacy content."],
        )

        deleted = delete_documents_by_source(self.vector_store, "REPORT.pdf")

        self.assertEqual(deleted, 2)
        self.assertEqual(self.vector_store.get()["ids"], [])

    def test_deletes_legacy_variant_when_canonical_source_exists(self) -> None:
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Canonical cats content.",
                    metadata={"source": "Report.pdf", "page": 1},
                )
            ],
        )
        self.vector_store._collection.upsert(
            ids=["legacy-upper"],
            embeddings=[self.embeddings.embed_query("cats")],
            metadatas=[{"source": "REPORT.pdf", "page": 2}],
            documents=["Legacy uppercase cats content."],
        )

        deleted = delete_documents_by_source(self.vector_store, "report.pdf")

        self.assertEqual(deleted, 2)
        self.assertEqual(self.vector_store.get()["ids"], [])

    def test_failed_multi_source_update_rolls_back_earlier_sources(self) -> None:
        from app.vector_store import _upsert_documents as real_upsert

        upsert_calls = 0

        def failing_second_upsert(vector_store, documents, ids):
            nonlocal upsert_calls
            upsert_calls += 1
            if upsert_calls == 2:
                raise VectorStoreError("simulated second-source failure")
            return real_upsert(vector_store, documents, ids)

        documents = [
            Document(page_content="Cats content.", metadata={"source": "one.pdf", "page": 1}),
            Document(page_content="Cats recipes.", metadata={"source": "two.pdf", "page": 1}),
        ]

        with patch("app.vector_store._upsert_documents", side_effect=failing_second_upsert):
            with self.assertRaisesRegex(VectorStoreError, "second-source failure"):
                add_documents(self.vector_store, documents, rollback=True)

        self.assertEqual(self.vector_store.get()["ids"], [])

    def test_replacement_rollback_restores_the_previous_index(self) -> None:
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Old cats content.",
                    metadata={"source": "pets.pdf", "page": 1},
                )
            ],
        )
        original_delete = self.vector_store.delete
        delete_calls = 0

        def flaky_delete(*args, **kwargs):
            nonlocal delete_calls
            delete_calls += 1
            if delete_calls == 1:
                raise RuntimeError("simulated stale deletion failure")
            return original_delete(*args, **kwargs)

        with patch.object(self.vector_store, "delete", side_effect=flaky_delete):
            with self.assertRaisesRegex(VectorStoreError, "replace indexed chunks"):
                add_documents(
                    self.vector_store,
                    [
                        Document(
                            page_content="New cats content.",
                            metadata={"source": "pets.pdf", "page": 2},
                        )
                    ],
                    rollback=True,
                )

        stored = self.vector_store.get(include=["metadatas", "documents"])
        self.assertEqual(len(stored["ids"]), 1)
        self.assertEqual(stored["documents"][0], "Old cats content.")
        self.assertEqual(stored["metadatas"][0]["page"], 1)

    def test_existing_source_lookup_avoids_a_full_metadata_scan(self) -> None:
        add_documents(
            self.vector_store,
            [
                Document(
                    page_content="Old cats content.",
                    metadata={"source": "pets.pdf", "page": 1},
                )
            ],
        )
        original_get = self.vector_store.get

        with patch.object(self.vector_store, "get", wraps=original_get) as get:
            add_documents(
                self.vector_store,
                [
                    Document(
                        page_content="New cats content.",
                        metadata={"source": "pets.pdf", "page": 2},
                    )
                ],
            )

        metadata_scans = [
            call
            for call in get.call_args_list
            if call.kwargs.get("include") == ["metadatas"]
        ]
        self.assertEqual(metadata_scans, [])

    def test_rejects_an_existing_collection_with_a_non_cosine_metric(self) -> None:
        l2_directory = self.persist_directory.parent / "l2_db"
        l2_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(l2_directory),
            collection_configuration={"hnsw": {"space": "l2"}},
        )
        l2_store._client.close()

        with self.assertRaisesRegex(VectorStoreConfigurationError, "cosine"):
            create_vector_store(self.embeddings, l2_directory)

    def test_records_and_validates_the_embedding_model(self) -> None:
        metadata_directory = self.persist_directory.parent / "metadata_db"
        first_embeddings = KeywordEmbeddings()
        first_embeddings.model_name = "example/embedding-a"
        first_store = create_vector_store(first_embeddings, metadata_directory)

        self.assertEqual(
            first_store._collection.metadata,
            {
                "schema_version": "2",
                "embedding_model": "example/embedding-a",
            },
        )
        first_store._client.close()

        second_embeddings = KeywordEmbeddings()
        second_embeddings.model_name = "example/embedding-b"
        with self.assertRaisesRegex(VectorStoreConfigurationError, "embedding model"):
            create_vector_store(second_embeddings, metadata_directory)

    def test_rejects_non_positive_result_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "k"):
            search_documents(self.vector_store, "cats", k=0)


if __name__ == "__main__":
    unittest.main()
