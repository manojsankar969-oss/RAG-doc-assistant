import os
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

from langchain_chroma import Chroma

from app.config import MAX_UPLOAD_SIZE_BYTES
from app.vector_store import delete_documents_by_source


INVALID_FILENAME_CHARACTERS = frozenset('<>:"/\\|?*')
WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{number}" for number in range(1, 10)}
    | {f"LPT{number}" for number in range(1, 10)}
)


class DocumentManagementError(ValueError):
    """Raised when an uploaded PDF cannot be safely managed."""


def _validate_filename(filename: str) -> str:
    if not isinstance(filename, str):
        raise DocumentManagementError("The uploaded filename is not valid.")

    path = Path(filename)
    if not filename or path.name != filename or PureWindowsPath(filename).name != filename:
        raise DocumentManagementError("The uploaded filename is not valid.")
    if (
        filename != filename.strip()
        or any(character in INVALID_FILENAME_CHARACTERS for character in filename)
        or any(ord(character) < 32 for character in filename)
    ):
        raise DocumentManagementError("The uploaded filename is not valid.")
    if path.name.split(".")[0].upper() in WINDOWS_RESERVED_NAMES:
        raise DocumentManagementError(
            f"'{filename}' uses a reserved Windows filename."
        )
    if path.suffix.lower() != ".pdf":
        raise DocumentManagementError(f"'{filename}' must be a PDF file.")

    return filename


def validate_pdf_upload(filename: str, content: bytes) -> str:
    """Validate an uploaded PDF name, size, and file signature."""
    safe_filename = _validate_filename(filename)
    if not isinstance(content, (bytes, bytearray)):
        raise DocumentManagementError(f"'{filename}' does not contain binary PDF data.")
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise DocumentManagementError(
            f"'{filename}' is larger than the {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB limit."
        )
    if b"%PDF-" not in bytes(content[:1024]):
        raise DocumentManagementError(f"'{filename}' does not have a valid PDF signature.")

    return safe_filename


def save_pdf_file(
    filename: str,
    content: bytes,
    documents_directory: str | Path,
) -> Path:
    """Save a validated PDF atomically in the local documents directory."""
    safe_filename = validate_pdf_upload(filename, content)
    directory = Path(documents_directory)
    directory.mkdir(parents=True, exist_ok=True)

    for existing_path in list_pdf_files(directory):
        if (
            existing_path.name.casefold() == safe_filename.casefold()
            and existing_path.name != safe_filename
        ):
            raise DocumentManagementError(
                f"A PDF named '{existing_path.name}' already exists. "
                "Windows filenames are case-insensitive, so choose a unique name."
            )

    destination = directory / safe_filename

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            prefix=f".{safe_filename}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
        os.replace(temporary_path, destination)
    except OSError as error:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise DocumentManagementError(f"Unable to save '{safe_filename}'.") from error

    return destination


def list_pdf_files(documents_directory: str | Path) -> list[Path]:
    """Return saved PDFs in a stable, case-insensitive filename order."""
    directory = Path(documents_directory)
    if not directory.is_dir():
        return []

    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.casefold(),
    )


def remove_pdf_file(
    filename: str,
    documents_directory: str | Path,
    vector_store: Chroma,
) -> None:
    """Remove a saved PDF and all indexed chunks that cite its filename."""
    directory = Path(documents_directory).resolve()
    safe_filename = _validate_filename(filename)
    document_path = (directory / safe_filename).resolve()

    if document_path.parent != directory:
        raise DocumentManagementError("The uploaded filename is not valid.")

    # Clean the index even when the file was already removed manually.
    delete_documents_by_source(vector_store, safe_filename)

    if document_path.is_file():
        try:
            document_path.unlink()
        except OSError as error:
            raise DocumentManagementError(
                f"Unable to remove saved PDF '{safe_filename}'."
            ) from error
