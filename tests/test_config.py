import os
import unittest
from unittest.mock import patch

import streamlit as st

from app.config import (
    DEFAULT_GEMINI_MAX_RETRIES,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TIMEOUT_SECONDS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    GoogleAPIKeyError,
    create_chat_model,
    create_gemini_model,
    get_google_api_key,
)


class GeminiConfigurationTests(unittest.TestCase):
    @patch("app.config.load_dotenv")
    def test_requires_a_google_api_key(self, load_dotenv) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
            with self.assertRaisesRegex(GoogleAPIKeyError, "GOOGLE_API_KEY"):
                get_google_api_key()

        load_dotenv.assert_called_once()

    @patch("app.config.load_dotenv")
    def test_reads_google_api_key_from_streamlit_secrets(self, load_dotenv) -> None:
        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": ""}),
            patch.object(st, "secrets", {"GOOGLE_API_KEY": "streamlit-test-key"}),
        ):
            try:
                api_key = get_google_api_key()
            except GoogleAPIKeyError:
                api_key = ""

        self.assertEqual(api_key, "streamlit-test-key")
        load_dotenv.assert_called_once()

    @patch("app.config.ChatGoogleGenerativeAI")
    @patch("app.config.load_dotenv")
    def test_creates_gemini_model_with_configured_key_and_model(
        self,
        load_dotenv,
        chat_model_class,
    ) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            model = create_gemini_model()

        chat_model_class.assert_called_once_with(
            model=DEFAULT_GEMINI_MODEL,
            api_key="test-key",
            timeout=DEFAULT_GEMINI_TIMEOUT_SECONDS,
            max_retries=DEFAULT_GEMINI_MAX_RETRIES,
        )
        self.assertIs(model, chat_model_class.return_value)
        load_dotenv.assert_called_once()

    @patch("app.config.ChatGoogleGenerativeAI")
    @patch("app.config.load_dotenv")
    def test_supports_custom_timeout_and_retries(
        self,
        load_dotenv,
        chat_model_class,
    ) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            create_gemini_model(timeout=5.0, max_retries=0)

        chat_model_class.assert_called_once_with(
            model=DEFAULT_GEMINI_MODEL,
            api_key="test-key",
            timeout=5.0,
            max_retries=0,
        )
        load_dotenv.assert_called_once()

    def test_rejects_invalid_timeout_and_retry_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "timeout"):
            create_gemini_model(timeout=0)
        with self.assertRaisesRegex(ValueError, "max_retries"):
            create_gemini_model(max_retries=-1)

    @patch("app.config.create_gemini_model")
    def test_create_chat_model_defaults_to_gemini(self, gemini_factory) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}):
            model = create_chat_model()

        gemini_factory.assert_called_once_with(
            model_name=DEFAULT_GEMINI_MODEL,
            timeout=DEFAULT_GEMINI_TIMEOUT_SECONDS,
            max_retries=DEFAULT_GEMINI_MAX_RETRIES,
        )
        self.assertIs(model, gemini_factory.return_value)

    @patch("app.config.create_gemini_model")
    def test_create_chat_model_accepts_provider_case_insensitively(
        self,
        gemini_factory,
    ) -> None:
        create_chat_model(provider="Gemini")

        gemini_factory.assert_called_once()

    @patch("langchain_ollama.ChatOllama")
    def test_create_chat_model_builds_ollama_from_environment(
        self,
        chat_ollama,
    ) -> None:
        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "ollama", "GOOGLE_API_KEY": ""},
        ):
            model = create_chat_model()

        chat_ollama.assert_called_once_with(
            model=DEFAULT_OLLAMA_MODEL,
            base_url=DEFAULT_OLLAMA_BASE_URL,
        )
        self.assertIs(model, chat_ollama.return_value)

    @patch("langchain_ollama.ChatOllama")
    def test_create_chat_model_accepts_explicit_ollama_settings(
        self,
        chat_ollama,
    ) -> None:
        create_chat_model(
            provider="ollama",
            model_name="qwen2.5:7b",
            ollama_base_url="http://host.docker.internal:11434",
        )

        chat_ollama.assert_called_once_with(
            model="qwen2.5:7b",
            base_url="http://host.docker.internal:11434",
        )

    def test_create_chat_model_rejects_an_unsupported_provider(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported LLM provider"):
            create_chat_model(provider="openai")


if __name__ == "__main__":
    unittest.main()
