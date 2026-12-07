import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from streamlit.errors import StreamlitSecretNotFoundError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENVIRONMENT_FILE = PROJECT_ROOT / ".env"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 60.0
DEFAULT_GEMINI_MAX_RETRIES = 2
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
LLM_PROVIDER = "gemini"

DOCUMENTS_DIRECTORY = PROJECT_ROOT / "documents"
DEFAULT_PERSIST_DIRECTORY = PROJECT_ROOT / "chroma_db"
DEFAULT_COLLECTION_NAME = "pdf_documents"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RESULT_COUNT = 4
DEFAULT_SCORE_THRESHOLD = 0.3

MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 1000


class GoogleAPIKeyError(ValueError):
    """Raised when the Google Gemini API key is missing."""


class LLMProviderConfigurationError(ValueError):
    """Raised when the selected language-model provider cannot be configured."""


def get_config_secret(name: str) -> str:
    """Read a local environment value or its Streamlit Cloud secret."""
    load_dotenv(dotenv_path=ENVIRONMENT_FILE, override=False)
    value = os.getenv(name, "").strip()
    if value:
        return value

    try:
        secret = st.secrets.get(name, "")
    except StreamlitSecretNotFoundError:
        return ""
    return secret.strip() if isinstance(secret, str) else ""


def get_google_api_key() -> str:
    """Load and return the Google API key without exposing it in errors."""
    api_key = get_config_secret("GOOGLE_API_KEY")
    if not api_key:
        raise GoogleAPIKeyError(
            "GOOGLE_API_KEY is missing. Configure it in .env or Streamlit Secrets."
        )
    return api_key


def create_gemini_model(
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: float = DEFAULT_GEMINI_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_GEMINI_MAX_RETRIES,
) -> ChatGoogleGenerativeAI:
    """Create the configured LangChain chat model for the Gemini Developer API."""
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero.")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=get_google_api_key(),
        timeout=timeout,
        max_retries=max_retries,
    )


def create_chat_model(
    provider: str | None = None,
    model_name: str | None = None,
    timeout: float = DEFAULT_GEMINI_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_GEMINI_MAX_RETRIES,
    ollama_base_url: str | None = None,
) -> BaseChatModel:
    """Return the configured chat model. Gemini is the default provider.

    Select Ollama with ``LLM_PROVIDER=ollama`` (or ``provider="ollama"``).
    Sentence Transformers and ChromaDB remain independent of this choice.
    """
    load_dotenv(dotenv_path=ENVIRONMENT_FILE, override=False)
    selected_provider = (
        provider
        if provider is not None
        else os.getenv("LLM_PROVIDER", LLM_PROVIDER)
    )
    normalized_provider = (
        selected_provider.strip().casefold()
        if isinstance(selected_provider, str)
        else ""
    )

    if normalized_provider == "gemini":
        return create_gemini_model(
            model_name=model_name or DEFAULT_GEMINI_MODEL,
            timeout=timeout,
            max_retries=max_retries,
        )

    if normalized_provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as error:
            raise LLMProviderConfigurationError(
                "Ollama support requires the 'langchain-ollama' package. "
                "Install the project requirements and try again."
            ) from error

        return ChatOllama(
            model=model_name or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=ollama_base_url
            or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        )

    raise ValueError(
        f"Unsupported LLM provider '{selected_provider}'. "
        "Use 'gemini' or 'ollama'."
    )
