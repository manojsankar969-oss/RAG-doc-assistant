from __future__ import annotations

import hashlib
import warnings
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import DEFAULT_COLLECTION_NAME, DEFAULT_PERSIST_DIRECTORY

COLLECTION_NAME = DEFAULT_COLLECTION_NAME
REQUIRED_DISTANCE_METRIC = "cosine"
SCHEMA_VERSION = "2"


class VectorStoreError(Exception):
    """Raised when the local Chroma collection cannot be used safely."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when an existing collection uses an incompatible configuration."""


def canonical_source_key(source: str) -> str:
    """Return a stable, case-insensitive key for a document filename."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string.")
    return source.strip().casefold()


def _collection_configuration(vector_store: Chroma) -> dict:
    """Read Chroma configuration without triggering its legacy-config warning."""
    collection = vector_store._collection
    model = getattr(collection, "_model", None)
    configuration = getattr(model, "configuration_json", None)
    if isinstance(configuration, dict):
        return configuration

    # Fallback for Chroma versions that do not expose configuration_json.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return getattr(collection, "configuration", None) or {}


def _distance_metric(vector_store: Chroma) -> str | None:
    configuration = _collection_configuration(vector_store)
    hnsw_configuration = configuration.get("hnsw") or {}
    return hnsw_configuration.get("space")


def create_vector_store(
    embeddings: Embeddings,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
) -> Chroma:
    """Open or create the persistent Chroma collection for PDF chunks."""
    directory = Path(persist_directory)
    directory.mkdir(parents=True, exist_ok=True)

    embedding_model = getattr(embeddings, "model_name", None)
    normalized_model = (
        embedding_model.strip()
        if isinstance(embedding_model, str) and embedding_model.strip()
        else None
    )
    collection_metadata = {"schema_version": SCHEMA_VERSION}
    if normalized_model is not None:
        collection_metadata["embedding_model"] = normalized_model

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(directory),
        collection_metadata=collection_metadata,
        collection_configuration={"hnsw": {"space": REQUIRED_DISTANCE_METRIC}},
    )

    metric = _distance_metric(vector_store)
    if metric != REQUIRED_DISTANCE_METRIC:
        vector_store._client.close()
        raise VectorStoreConfigurationError(
            f"The existing Chroma collection uses the '{metric}' distance metric. "
            f"This application requires '{REQUIRED_DISTANCE_METRIC}'. "
            "Delete or rebuild the local chroma_db directory before using it."
        )

    stored_metadata = getattr(vector_store._collection, "metadata", None) or {}
    stored_schema = stored_metadata.get("schema_version")
    if stored_schema is not None and str(stored_schema) != SCHEMA_VERSION:
        vector_store._client.close()
        raise VectorStoreConfigurationError(
            f"The existing Chroma collection uses schema version '{stored_schema}'. "
            f"This application requires version '{SCHEMA_VERSION}'. "
            "Delete or rebuild the local chroma_db directory."
        )

    stored_model = stored_metadata.get("embedding_model")
    if (
        isinstance(stored_model, str)
        and normalized_model is not None
        and stored_model != normalized_model
    ):
        vector_store._client.close()
        raise VectorStoreConfigurationError(
            f"The existing Chroma collection was built with embedding model "
            f"'{stored_model}', but this application is configured for "
            f"'{normalized_model}'. Delete or rebuild the local chroma_db directory."
        )

    return vector_store


def _existing_ids(
    vector_store: Chroma,
    source_key: str,
    source: str,
    scan_legacy: bool = False,
) -> set[str]:
    """Find chunks for a source, using indexed filters before a legacy scan."""
    try:
        canonical_ids = set(
            vector_store.get(where={"source_key": source_key}, include=[])["ids"]
        )
        # Support collections created before source_key was added to the metadata.
        ids = set(canonical_ids)
        ids.update(vector_store.get(where={"source": source}, include=[])["ids"])
    except Exception as error:
        raise VectorStoreError("Unable to inspect existing document chunks.") from error

    if canonical_ids and not scan_legacy:
        return ids

    # Without canonical rows, the collection may still hold legacy rows with a
    # different filename casing (for example, both "Report.pdf" and
    # "report.pdf"). Scan once to collect every legacy variant.
    try:
        stored = vector_store.get(include=["metadatas"])
    except Exception as error:
        raise VectorStoreError("Unable to inspect existing document chunks.") from error

    for stored_id, metadata in zip(stored["ids"], stored["metadatas"]):
        if not isinstance(metadata, dict):
            continue
        stored_source = metadata.get("source_key") or metadata.get("source")
        if isinstance(stored_source, str) and stored_source.casefold() == source_key:
            ids.add(stored_id)

    return ids


def _source_snapshot(vector_store: Chroma, ids: set[str]) -> list[dict[str, object]]:
    """Capture the exact chunks that will be overwritten or removed."""
    if not ids:
        return []

    try:
        stored = vector_store.get(
            ids=list(ids),
            include=["metadatas", "documents", "embeddings"],
        )
    except Exception as error:
        raise VectorStoreError("Unable to snapshot existing document chunks.") from error

    return [
        {
            "id": stored_id,
            "metadata": metadata,
            "document": document,
            "embedding": embedding,
        }
        for stored_id, metadata, document, embedding in zip(
            stored["ids"],
            stored["metadatas"],
            stored["documents"],
            stored["embeddings"],
        )
        if isinstance(metadata, dict) and isinstance(document, str)
    ]


def _restore_snapshot(
    vector_store: Chroma,
    snapshot: list[dict[str, object]],
    source_key: str,
    source: str,
) -> None:
    """Restore a source snapshot after a failed replacement."""
    current_ids = _existing_ids(vector_store, source_key, source)
    if current_ids:
        try:
            vector_store.delete(ids=list(current_ids))
        except Exception as error:
            raise VectorStoreError(
                "Unable to clear a partially updated document index."
            ) from error

    if not snapshot:
        return

    ids = [str(item["id"]) for item in snapshot]
    embeddings = [item["embedding"] for item in snapshot]
    if any(embedding is None for embedding in embeddings):
        embedding_function = getattr(vector_store, "_embedding_function", None)
        if embedding_function is None:
            raise VectorStoreError("Unable to rebuild document embeddings.")
        try:
            embeddings = embedding_function.embed_documents(
                [str(item["document"]) for item in snapshot]
            )
        except Exception as error:
            raise VectorStoreError("Unable to rebuild document embeddings.") from error

    try:
        vector_store._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=[item["metadata"] for item in snapshot],
            documents=[str(item["document"]) for item in snapshot],
        )
    except Exception as error:
        raise VectorStoreError("Unable to restore the previous document index.") from error


def _public_document(document: Document) -> Document:
    """Hide internal indexing metadata from callers and the UI."""
    metadata = {
        key: value
        for key, value in document.metadata.items()
        if key != "source_key"
    }
    return Document(page_content=document.page_content, metadata=metadata)


def _chunk_ids(source_key: str, documents: list[Document]) -> list[str]:
    ids = []
    for index, document in enumerate(documents):
        page = document.metadata.get("page", "unknown")
        identity = f"{source_key}|{page}|{index}|{document.page_content}"
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())
    return ids


def _upsert_documents(
    vector_store: Chroma,
    documents: list[Document],
    ids: list[str],
) -> None:
    embedding_function = getattr(vector_store, "_embedding_function", None)
    if embedding_function is None:
        raise VectorStoreError("The vector store has no embedding function.")

    try:
        embeddings = embedding_function.embed_documents(
            [document.page_content for document in documents]
        )
    except Exception as error:
        raise VectorStoreError("Unable to generate document embeddings.") from error

    if len(embeddings) != len(documents):
        raise VectorStoreError("Embedding count does not match document count.")

    try:
        vector_store._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=[document.metadata for document in documents],
            documents=[document.page_content for document in documents],
        )
    except Exception as error:
        raise VectorStoreError("Unable to write document chunks to Chroma.") from error


def add_documents(
    vector_store: Chroma,
    documents: list[Document],
    rollback: bool = False,
) -> None:
    """Store chunks using stable IDs, replacing stale chunks for each source.

    Set ``rollback`` when a failed update must put the previous index entries
    back, for example when replacing an already saved PDF.
    """
    if not documents:
        return

    documents_by_source: dict[str, list[Document]] = defaultdict(list)

    for document in documents:
        source = document.metadata.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                "Every document chunk must have a non-empty 'source' value in its metadata."
            )
        if (
            not isinstance(document.page_content, str)
            or not document.page_content.strip()
        ):
            raise ValueError("Document chunks must not contain empty text.")
        documents_by_source[canonical_source_key(source)].append(document)

    applied: list[tuple[str, str, list[dict[str, object]]]] = []

    for source_key, source_documents in documents_by_source.items():
        source = str(source_documents[0].metadata["source"])
        prepared_documents = []
        for document in source_documents:
            metadata = dict(document.metadata)
            metadata["source_key"] = source_key
            prepared_documents.append(
                Document(page_content=document.page_content, metadata=metadata)
            )

        ids = _chunk_ids(source_key, prepared_documents)
        snapshot: list[dict[str, object]] = []
        mutated = False

        try:
            previous_ids = _existing_ids(vector_store, source_key, source)
            if rollback:
                snapshot = _source_snapshot(vector_store, previous_ids)

            # Mark the source as mutating before the write so a partially
            # completed upsert is also covered by the rollback path.
            mutated = True
            _upsert_documents(vector_store, prepared_documents, ids)

            stale_ids = previous_ids - set(ids)
            if stale_ids:
                vector_store.delete(ids=list(stale_ids))
        except Exception as error:
            if rollback:
                restoration_error = None
                if mutated:
                    try:
                        _restore_snapshot(
                            vector_store,
                            snapshot,
                            source_key,
                            source,
                        )
                    except Exception as restore_error:
                        restoration_error = restore_error

                for applied_key, applied_source, applied_snapshot in reversed(applied):
                    try:
                        _restore_snapshot(
                            vector_store,
                            applied_snapshot,
                            applied_key,
                            applied_source,
                        )
                    except Exception as restore_error:
                        restoration_error = restoration_error or restore_error

                if restoration_error is not None:
                    error.add_note(f"Index rollback also failed: {restoration_error}")

            if isinstance(error, VectorStoreError):
                raise
            raise VectorStoreError(
                f"Unable to replace indexed chunks for '{source}'."
            ) from error
        else:
            if rollback:
                applied.append((source_key, source, snapshot))


def delete_documents_by_source(vector_store: Chroma, source: str) -> int:
    """Delete every stored chunk that belongs to a document filename."""
    source_key = canonical_source_key(source)
    ids = _existing_ids(vector_store, source_key, source, scan_legacy=True)
    if not ids:
        return 0

    try:
        vector_store.delete(ids=list(ids))
    except Exception as error:
        raise VectorStoreError(f"Unable to delete indexed chunks for '{source}'.") from error
    return len(ids)


def search_documents_with_scores(
    vector_store: Chroma,
    query: str,
    k: int = 4,
) -> list[tuple[Document, float]]:
    """Return similar chunks and their cosine distances for a non-empty query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    try:
        results = vector_store.similarity_search_with_score(query=query, k=k)
    except Exception as error:
        raise VectorStoreError("Unable to search the local document index.") from error

    return [(_public_document(document), float(distance)) for document, distance in results]


def search_documents(
    vector_store: Chroma,
    query: str,
    k: int = 4,
) -> list[Document]:
    """Return the k most similar stored chunks for a non-empty query."""
    return [
        document
        for document, _ in search_documents_with_scores(vector_store, query, k)
    ]
