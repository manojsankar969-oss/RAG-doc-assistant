from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_config_secret


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def create_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> HuggingFaceEmbeddings:
    """Create a Sentence Transformers embedder for documents and queries."""
    token = get_config_secret("HF_TOKEN")
    if token:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"token": token},
            encode_kwargs={"normalize_embeddings": True},
        )

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
