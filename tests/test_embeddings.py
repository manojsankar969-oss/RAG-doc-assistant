import os
import unittest
from unittest.mock import patch

from app.embeddings import DEFAULT_EMBEDDING_MODEL, create_embeddings


class CreateEmbeddingsTests(unittest.TestCase):
    @patch("app.embeddings.HuggingFaceEmbeddings")
    def test_creates_embedder_with_default_model(self, embedder_class) -> None:
        embedder = create_embeddings()

        embedder_class.assert_called_once_with(
            model_name=DEFAULT_EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.assertIs(embedder, embedder_class.return_value)

    @patch("app.embeddings.HuggingFaceEmbeddings")
    def test_creates_embedder_with_custom_model(self, embedder_class) -> None:
        custom_model = "example/custom-embedding-model"

        create_embeddings(custom_model)

        embedder_class.assert_called_once_with(  # type: ignore[attr-defined]
            model_name=custom_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    @patch("app.embeddings.HuggingFaceEmbeddings")
    def test_passes_optional_hugging_face_token_to_model_download(
        self,
        embedder_class,
    ) -> None:
        with patch.dict(os.environ, {"HF_TOKEN": "hf-test-token"}):
            create_embeddings()

        embedder_class.assert_called_once_with(
            model_name=DEFAULT_EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
            model_kwargs={"token": "hf-test-token"},
        )


if __name__ == "__main__":
    unittest.main()
