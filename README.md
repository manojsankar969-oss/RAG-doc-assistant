# AI Document Assistant – RAG-Based PDF Chatbot

An intelligent PDF question-answering application built with **Python, Streamlit, LangChain, ChromaDB, Sentence Transformers, and Google Gemini**, with optional local answers through **Ollama**.

AI Document Assistant allows users to upload one or more PDF documents and interact with their contents through a conversational interface. Using **Retrieval-Augmented Generation (RAG)**, the application retrieves relevant information from uploaded documents and uses the configured language model to generate context-aware answers. Gemini is the default provider; Ollama can be enabled for fully local answer generation.

The application is designed to answer questions using the uploaded documents rather than relying on general knowledge. If the required information cannot be found, it returns:

> I couldn't find the answer in the uploaded documents.

For the full file-by-file reference, architecture details, security notes, and maintenance workflow, see [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

---

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [How It Works](#how-it-works)
- [Project Architecture](#project-architecture)
- [Prerequisites](#prerequisites)
- [Installation and Setup](#installation-and-setup)
- [Environment Configuration](#environment-configuration)
- [Running the Application](#running-the-application)
- [How to Use](#how-to-use)
- [Example Questions](#example-questions)
- [Testing](#testing)
- [Error Handling and Troubleshooting](#error-handling-and-troubleshooting)
- [Future Enhancements](#future-enhancements)

---

## Key Features

- **Multiple PDF Uploads:** Upload and process multiple PDF documents.
- **PDF Validation:** Validate filenames, Windows reserved names, file signatures, file size, and page count before processing.
- **Text Extraction:** Extract text while preserving document filenames and page numbers.
- **Index Safety:** Verify the Chroma cosine metric, use deterministic chunk IDs, avoid duplicate chunks when a document is re-uploaded, and restore the previous index if a replacement fails.
- **Intelligent Text Chunking:** Split extracted text into smaller, overlapping chunks for better retrieval.
- **Local Embeddings:** Generate text embeddings using Sentence Transformers.
- **Persistent Vector Storage:** Store and retrieve document embeddings using ChromaDB.
- **AI-Powered Question Answering:** Generate answers using Google Gemini (default) or a local Ollama model based on retrieved document content.
- **Source Citations:** Display source filenames, page numbers, relevance scores, and retrieved text.
- **Document Management:** Upload, view, and remove processed PDF documents.
- **Session-Based Chat History:** Maintain conversation history during the current browser session.
- **Error Handling:** Handle invalid PDFs, missing API keys, classified provider failures, timeouts, and unrelated questions.
- **Context-Aware Responses:** Instruct the AI to answer using retrieved document excerpts only.
- **Bounded Requests:** Use a 60-second Gemini timeout and a maximum of two retries.
- **Provider Factory:** Route chat-model creation through one factory so Gemini and Ollama can be selected without changing retrieval or the UI.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Streamlit | Interactive web application |
| LangChain | Document processing, retrieval, and LLM integration |
| PyPDF | PDF text extraction |
| Sentence Transformers | Local text embedding generation |
| ChromaDB | Persistent vector database |
| Google Gemini | Default AI-powered answer generation |
| Ollama (optional) | Local AI-powered answer generation |
| python-dotenv | Environment variable management |

### Embedding Model

The application uses:

`sentence-transformers/all-MiniLM-L6-v2`

- Runs locally after the initial model download.
- Converts text into numerical vector representations.
- Produces 384-dimensional embeddings.
- Supports semantic similarity search.

### Language Model

The default chat model is:

`gemini-3.5-flash-lite`

Google Gemini generates answers using the relevant text retrieved from the uploaded documents. The embedding model and ChromaDB index are independent of this choice.

#### Optional: Local Ollama Provider

Set `LLM_PROVIDER=ollama` in `.env` to generate answers with a local Ollama server instead. The default Ollama model is `llama3.2` and the default server URL is `http://localhost:11434`. In this mode, document excerpts are sent only to your local Ollama instance, not to Google.

---

## How It Works

The application follows a Retrieval-Augmented Generation (RAG) workflow.

### RAG Pipeline

1. **PDF Upload:** The user uploads one or more PDF documents.
2. **Text Extraction:** PyPDF extracts text from individual PDF pages.
3. **Text Chunking:** Extracted text is divided into smaller chunks of approximately 1,000 characters with a 200-character overlap.
4. **Embedding Generation:** Sentence Transformers converts each text chunk into a numerical vector.
5. **Vector Storage:** ChromaDB stores the embeddings along with document metadata.
6. **Question Embedding:** The user's question is converted into an embedding.
7. **Similarity Search:** ChromaDB retrieves the most relevant document chunks.
8. **Relevance Filtering:** Weakly related results are filtered using a similarity threshold.
9. **Context Augmentation:** Relevant document excerpts are provided to the configured language model along with the user's question.
10. **Answer Generation:** Gemini (default) or Ollama generates an answer using the retrieved document context.
11. **Source Display:** The application displays the answer along with its source filename, page number, and retrieved text.

### RAG Architecture

```text
                 USER
                  |
                  v
             Upload PDF
                  |
                  v
           PDF Text Extraction
                  |
                  v
             Text Chunking
                  |
                  v
          Embedding Generation
                  |
                  v
             ChromaDB
          (Vector Storage)
                  |
                  |
          User Asks Question
                  |
                  v
          Question Embedding
                  |
                  v
          Similarity Search
                  |
                  v
          Relevant Text Chunks
                  |
                  v
          Relevance Filtering
                  |
                  v
          Retrieved PDF Context
                  |
                  v
       Gemini (default) or Ollama
                  |
                  v
           Generated Answer
                  |
                  v
          Answer + Sources
```

Chunk overlap helps preserve context across chunk boundaries. Similarity filtering reduces the likelihood of sending unrelated document content to the language model.

---

## Project Architecture

```text
rag-document-assistant/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # Streamlit interface and application flow
│   ├── config.py            # Environment variables and chat-provider factory
│   ├── pdf_reader.py        # PDF validation and text extraction
│   ├── chunking.py          # Text splitting and overlap handling
│   ├── embeddings.py        # Sentence Transformers integration
│   ├── vector_store.py      # ChromaDB storage and retrieval
│   ├── rag_pipeline.py      # RAG retrieval and answer generation
│   └── document_manager.py  # PDF upload and document removal
│
├── documents/               # Uploaded PDF documents
│
├── chroma_db/               # Persistent vector database
│
├── tests/
│   ├── test_chunking.py
│   ├── test_config.py
│   ├── test_embeddings.py
│   ├── test_gemini.py
│   ├── test_pdf_reader.py
│   ├── test_rag_pipeline.py
│   ├── test_vector_store.py
│   └── ...                  # Additional application tests
│
├── .env                     # Local environment variables
├── .env.example             # Environment variable template
├── .gitignore               # Git exclusion rules
├── requirements.txt         # Python dependencies
├── README.md                # Project overview and quick-start documentation
└── PROJECT_GUIDE.md         # Detailed file-by-file architecture and maintenance guide
```

**Note:** The `documents/` and `chroma_db/` directories are generated when the application processes documents. They are excluded from Git.

---

## Prerequisites

Before running the project, ensure you have:

- Windows operating system.
- Python 3.13 installed.
- VS Code or another code editor.
- An existing project virtual environment named `venv`.
- A Google Gemini API key (default provider), or a local Ollama installation.
- An active internet connection for the initial embedding-model download and Gemini API requests. Ollama can run fully offline after the model is pulled.

**Important:** This project uses the existing `venv` directory. There is no need to create or replace the virtual environment.

---

## Installation and Setup

### 1. Open the Project Directory

Open the terminal in VS Code and navigate to the project directory.

```powershell
cd C:\proj_folder\rag-document-assistant
```

Replace the example path with your actual project location.

### 2. Verify the Virtual Environment

Check the Python version:

```powershell
.\venv\Scripts\python.exe --version
```

Check pip:

```powershell
.\venv\Scripts\python.exe -m pip --version
```

### 3. Install Dependencies

Install all required Python packages:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Verify Dependencies

Check whether the installed packages have any dependency conflicts:

```powershell
.\venv\Scripts\python.exe -m pip check
```

---

## Environment Configuration

The application requires a Google Gemini API key to generate AI responses.

### Step 1: Obtain an API Key

Generate a Gemini API key through Google AI Studio:

https://aistudio.google.com/apikey

### Step 2: Configure the Environment File

Copy `.env.example` to `.env` if the `.env` file does not already exist.

### Step 3: Add Your API Key

Open `.env` and add:

```dotenv
GOOGLE_API_KEY=your-google-gemini-api-key
```

Replace the placeholder with your actual API key.

**Security Notes:**

- Never hardcode API keys in Python source files.
- Never commit `.env` to GitHub.
- Keep `.env.example` free of real credentials.
- The `.gitignore` file should exclude `.env`.

### Optional: Use Ollama Instead of Gemini

To generate answers with a local Ollama server, install Ollama, start it, and pull a model:

```powershell
ollama serve
ollama pull llama3.2
```

Then set these values in `.env`:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

Gemini remains the default when `LLM_PROVIDER` is unset. To switch back, set `LLM_PROVIDER=gemini` or remove the line. The local embedding model and ChromaDB index do not change between providers.

---

## Running the Application

Run the following command from the project root:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\app\main.py
```

Once the application starts, Streamlit displays a local URL in the terminal.

Open the application in your browser:

```text
http://localhost:8501
```

Using `python -m streamlit` ensures that Streamlit runs through the project's existing virtual environment.

---

## How to Use

Follow these steps to interact with the AI Document Assistant.

1. Open the application in your browser.
2. Navigate to the sidebar.
3. Upload one or more PDF documents.
4. Click **Process PDFs** to extract, chunk, embed, and index the documents.
5. Wait until document processing is completed.
6. Enter a question related to the uploaded PDFs.
7. Review the AI-generated answer.
8. Expand the **Sources** section to inspect the supporting document excerpts and page numbers.
9. Use the **Remove** option to delete a document and its indexed chunks.
10. Use **Clear chat** to clear the current conversation history without deleting uploaded documents.

---

## Example Questions

Users can ask questions based on the contents of their uploaded PDF documents.

Examples:

- What is the main topic of this document?
- Summarize the first section.
- What is the deadline mentioned on page 3?
- List the key requirements.
- What action should a user take?
- Explain the important concepts discussed in this document.

If the uploaded documents do not contain sufficient relevant information, the application returns:

> I couldn't find the answer in the uploaded documents.

---

## Testing

The project includes unit and end-to-end tests for the major application components. Chat-model calls are mocked, so the test suite does not consume API quota or require an Ollama server.

### Run All Tests

```powershell
.\venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

### Run End-to-End Pipeline Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_end_to_end.py" -v
```

### Compile Application and Test Files

```powershell
.\venv\Scripts\python.exe -m compileall -q .\app .\tests
```

### Test Coverage

The tests cover:

- PDF extraction and validation.
- Text chunking and overlap.
- Embedding generation.
- Vector database operations.
- RAG retrieval and answer generation.
- Gemini response handling.
- Gemini/Ollama provider selection and configuration.
- Document management.
- Streamlit application behavior.
- Multiple PDF processing.
- Invalid and unsupported PDFs.
- Questions unrelated to uploaded documents.
- Missing API key handling.
- Classified provider errors and unsupported responses.
- Chroma metric mismatch and case-insensitive source replacement.
- Upload/index rollback and missing-file cleanup.
- Upload size and PDF page limits.

---

## Error Handling and Troubleshooting

### 1. Missing Gemini API Key

**Problem:** `GOOGLE_API_KEY is missing`.

**Solution:** Verify that `.env` exists in the project root and contains a valid API key.

### 2. Streamlit Cannot Import Application Modules

**Problem:** Python cannot locate modules inside the `app` directory.

**Solution:** Run Streamlit from the project root:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\app\main.py
```

### 3. PDF Contains No Extractable Text

**Problem:** The uploaded PDF contains scanned pages or images instead of selectable text.

**Solution:** OCR support may be required to extract text from scanned documents.

### 4. Gemini API Request Failure

**Problem:** Gemini cannot generate a response.

**Solution:** Check:

- Google Gemini API key.
- Internet connection.
- Google AI Studio API usage limits.
- Available API quota.

### 5. Ollama Connection or Model Failure

**Problem:** The application cannot reach Ollama or the configured model is missing.

**Solution:** Confirm that `ollama serve` is running, `OLLAMA_BASE_URL` points to the correct host and port, and the model named by `OLLAMA_MODEL` has been pulled with `ollama pull <model>`. Set `LLM_PROVIDER=gemini` to switch back to the default provider.

### 6. Irrelevant or Missing Answers

**Problem:** The application cannot find relevant information or produces an insufficient answer.

**Solution:** Try a more specific question and verify that the PDF was successfully processed. Retrieval quality depends on the extracted text, chunking strategy, and similarity threshold.

### 7. Chroma Metric Mismatch

**Problem:** The application reports that the existing collection uses a metric other than `cosine`.

**Solution:** The local index was created with an incompatible distance metric, embedding model, or collection schema. Back up or remove the local `chroma_db/` directory and re-process the PDFs. Do not delete the directory unless you accept that the index must be rebuilt.

### 8. Duplicate Filename Differing Only by Case

**Problem:** Uploading `report.pdf` when `Report.pdf` already exists is rejected on Windows.

**Solution:** Use one filename casing per document. Windows treats these names as the same file, so allowing both would leave orphaned index entries.

---

## Future Enhancements

Potential improvements for future versions include:

- PDF preview with highlighted source passages.
- OCR support for scanned PDF documents.
- Configurable chunk size and overlap.
- User-selectable embedding models.
- Provider selection in the Streamlit sidebar instead of `.env`.
- Support for additional document formats.
- Improved retrieval ranking and source citations.
- Authentication and user-specific document isolation.
- Docker-based deployment.
- Automated end-to-end browser testing.
- Cloud deployment with secure secret management.

---

## Project Goals

The primary goal of this project is to demonstrate how Retrieval-Augmented Generation can be used to build a practical document question-answering system.

It combines document processing, semantic search, vector databases, and large language models into a single application.

**AI Document Assistant makes information inside PDF documents easier to access, search, and understand.**

---

**Built with Python, Streamlit, LangChain, ChromaDB, Sentence Transformers, and Google Gemini.**#   R A G - d o c - a s s i s t a n t  
 