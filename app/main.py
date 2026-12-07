import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Streamlit may put only this script's directory on sys.path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.chunking import split_documents
from app.config import DOCUMENTS_DIRECTORY, GoogleAPIKeyError
from app.document_manager import (
    DocumentManagementError,
    list_pdf_files,
    remove_pdf_file,
    save_pdf_file,
    validate_pdf_upload,
)
from app.embeddings import create_embeddings
from app.pdf_reader import PDFProcessingError, extract_pdf
from app.rag_pipeline import (
    GeminiAPIError,
    LLMProviderError,
    answer_question,
    retrieve_context,
)
from app.vector_store import (
    VectorStoreError,
    add_documents,
    create_vector_store,
    delete_documents_by_source,
)

logger = logging.getLogger(__name__)


@st.cache_resource
def get_embeddings() -> HuggingFaceEmbeddings:
    return create_embeddings()


@st.cache_resource
def get_vector_store() -> Chroma:
    return create_vector_store(get_embeddings())


def _process_uploaded_pdf(filename: str, content: bytes) -> int:
    """Process one upload and keep the saved file and index consistent."""
    safe_filename = validate_pdf_upload(filename, content)
    destination = DOCUMENTS_DIRECTORY / safe_filename
    previous_content = destination.read_bytes() if destination.is_file() else None

    with TemporaryDirectory() as temporary_directory:
        staged_pdf = Path(temporary_directory) / safe_filename
        staged_pdf.write_bytes(content)
        pages = extract_pdf(staged_pdf)
        chunks = split_documents(pages)

    saved_path = save_pdf_file(safe_filename, content, DOCUMENTS_DIRECTORY)
    try:
        add_documents(get_vector_store(), chunks, rollback=True)
    except Exception:
        # add_documents() restores the previous index entries. Keep the saved
        # PDF consistent with that restored index.
        if previous_content is None:
            try:
                delete_documents_by_source(get_vector_store(), safe_filename)
            except Exception:
                logger.exception("Unable to clean up a failed document index entry.")
            saved_path.unlink(missing_ok=True)
        else:
            try:
                save_pdf_file(safe_filename, previous_content, DOCUMENTS_DIRECTORY)
            except Exception:
                logger.exception("Unable to restore the previous PDF after a failed update.")
        raise

    return len(chunks)


def _render_sources(sources: list[dict[str, object]]) -> None:
    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            page = source.get("page")
            page_label = f" - page {page}" if page not in (None, "unknown") else ""
            st.write(f"{source.get('source', 'Unknown document')}{page_label}")
            score = source.get("score")
            if isinstance(score, (int, float)):
                st.caption(f"Relevance score: {score:.2f}")
            st.text(str(source.get("content", "")))


def _render_chat_history() -> None:
    for message in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(message["question"])
        with st.chat_message("assistant"):
            st.markdown(message["answer"])
            _render_sources(message["sources"])


def _render_sidebar() -> None:
    st.sidebar.header("Documents")
    st.sidebar.caption(
        "Upload PDFs, process them once, then ask questions about their contents."
    )
    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    if st.sidebar.button(
        "Process PDFs",
        disabled=not uploaded_files,
        key="process_documents",
    ):
        processed = 0
        with st.sidebar.spinner("Extracting, chunking, and indexing PDFs..."):
            for uploaded_file in uploaded_files:
                try:
                    chunk_count = _process_uploaded_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                except (
                    DocumentManagementError,
                    PDFProcessingError,
                    VectorStoreError,
                    OSError,
                    ValueError,
                ) as error:
                    st.sidebar.error(f"{uploaded_file.name}: {error}")
                except Exception:
                    logger.exception("Unexpected document processing error.")
                    st.sidebar.error(
                        f"{uploaded_file.name}: an unexpected error occurred."
                    )
                else:
                    processed += 1
                    st.sidebar.success(
                        f"{uploaded_file.name}: processed into {chunk_count} text chunks."
                    )

        if processed:
            st.sidebar.caption(f"Processed {processed} PDF(s) in this run.")

    st.sidebar.divider()
    st.sidebar.subheader("Processed PDFs")
    saved_documents = list_pdf_files(DOCUMENTS_DIRECTORY)
    if not saved_documents:
        st.sidebar.info("No processed PDFs yet. Upload one to get started.")
    else:
        st.sidebar.caption(f"{len(saved_documents)} document(s) available for search.")

    for document_path in saved_documents:
        columns = st.sidebar.columns([3, 1])
        columns[0].write(document_path.name)
        if columns[1].button("Remove", key=f"remove_{document_path.name}"):
            try:
                remove_pdf_file(
                    document_path.name,
                    DOCUMENTS_DIRECTORY,
                    get_vector_store(),
                )
            except (DocumentManagementError, VectorStoreError, OSError, ValueError) as error:
                st.sidebar.error(f"{document_path.name}: {error}")
            else:
                st.rerun()

    if st.sidebar.button("Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="AI Document Assistant",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("AI Document Assistant")
    st.caption(
        "Ask questions grounded in your uploaded PDFs. Sources and page numbers are "
        "shown with every answer."
    )

    st.session_state.setdefault("chat_history", [])
    _render_sidebar()
    _render_chat_history()

    question = st.chat_input("Ask a question about your PDFs...")
    if not question:
        if not st.session_state.chat_history:
            st.info(
                "Start by uploading one or more PDFs in the sidebar, then click "
                "**Process PDFs**."
            )
        return

    with st.chat_message("user"):
        st.write(question)

    try:
        with st.spinner("Searching your documents..."):
            retrieval_result = retrieve_context(get_vector_store(), question)
            answer = answer_question(question, retrieval_result)
    except (
        GeminiAPIError,
        LLMProviderError,
        GoogleAPIKeyError,
        VectorStoreError,
        OSError,
        ValueError,
    ) as error:
        with st.chat_message("assistant"):
            st.error(str(error))
        return
    except Exception:
        logger.exception("Unexpected question-answering error.")
        with st.chat_message("assistant"):
            st.error("An unexpected error occurred while answering the question.")
        return

    sources = []
    for index, document in enumerate(retrieval_result.documents):
        score = (
            retrieval_result.scores[index]
            if index < len(retrieval_result.scores)
            else None
        )
        sources.append(
            {
                "source": str(document.metadata.get("source", "Unknown document")),
                "page": document.metadata.get("page", "unknown"),
                "content": document.page_content,
                "score": score,
            }
        )

    st.session_state.chat_history.append(
        {"question": question, "answer": answer, "sources": sources}
    )

    with st.chat_message("assistant"):
        st.markdown(answer)
        _render_sources(sources)


if __name__ == "__main__":
    main()
