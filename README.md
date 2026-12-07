# 🤖 AI Document Assistant – RAG-Based PDF Chatbot

An intelligent PDF question-answering application built using **Python, Streamlit, LangChain, ChromaDB, Sentence Transformers, and Google Gemini**, with optional local AI responses through **Ollama**.

AI Document Assistant allows users to upload multiple PDF documents and ask questions about their contents through an interactive chat interface.

Using **Retrieval-Augmented Generation (RAG)**, the application retrieves relevant information from uploaded documents and generates context-aware answers using an AI language model.

Gemini is the default AI provider, while Ollama can be configured for fully local answer generation.

The application answers questions based on uploaded documents rather than general knowledge. If the required information is unavailable, it responds:

> I couldn't find the answer in the uploaded documents.

For detailed architecture, file explanations, security notes, and maintenance instructions, refer to [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

---

## 📑 Table of Contents

1. [Key Features](#-key-features)
2. [Technology Stack](#-technology-stack)
3. [How It Works](#-how-it-works)
4. [Project Architecture](#-project-architecture)
5. [Prerequisites](#-prerequisites)
6. [Installation and Setup](#-installation-and-setup)
7. [Environment Configuration](#-environment-configuration)
8. [Streamlit Community Cloud Deployment](#-streamlit-community-cloud-deployment)
9. [Running the Application](#-running-the-application)
10. [How to Use](#-how-to-use)
11. [Example Questions](#-example-questions)
12. [Testing](#-testing)
13. [Error Handling and Troubleshooting](#-error-handling-and-troubleshooting)
14. [Future Enhancements](#-future-enhancements)
15. [Project Goals](#-project-goals)

---

## ✨ Key Features

- **Multiple PDF Uploads:** Upload and process multiple PDF documents.
- **PDF Validation:** Validate filenames, file signatures, file sizes, and page limits.
- **Text Extraction:** Extract PDF text while preserving filenames and page numbers.
- **Intelligent Text Chunking:** Divide extracted text into smaller, overlapping chunks.
- **Local Embeddings:** Generate text embeddings using Sentence Transformers.
- **Vector Storage:** Store and retrieve document embeddings using ChromaDB.
- **AI-Powered Question Answering:** Generate answers using Google Gemini or local Ollama.
- **Source Citations:** Display source filenames, page numbers, relevance scores, and retrieved text.
- **Document Management:** Upload, view, and remove processed documents.
- **Session-Based Chat History:** Maintain conversation history during the browser session.
- **Context-Aware Responses:** Generate answers using retrieved document excerpts only.
- **Error Handling:** Handle invalid PDFs, missing API keys, provider failures, and timeouts.
- **Index Safety:** Prevent duplicate chunks and restore previous indexes if document replacement fails.
- **Bounded Requests:** Use a 60-second Gemini timeout with a maximum of two retries.
- **Provider Factory:** Switch between Gemini and Ollama without modifying the retrieval pipeline or user interface.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Streamlit | Interactive web interface |
| LangChain | Document processing and LLM integration |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embedding generation |
| ChromaDB | Persistent vector database |
| Google Gemini | Default AI response generation |
| Ollama | Optional local AI provider |
| python-dotenv | Environment variable management |

### Embedding Model

The application uses:

`sentence-transformers/all-MiniLM-L6-v2`

- Runs locally after the initial model download.
- Converts text into numerical vector representations.
- Produces 384-dimensional embeddings.
- Supports semantic similarity search.

### Language Model

**Default model:** `gemini-3.5-flash-lite`

Google Gemini generates answers using relevant text retrieved from uploaded documents.

The embedding model and ChromaDB index remain independent of the selected language model.

### Optional Local AI – Ollama

Ollama can be used instead of Gemini for local answer generation.

Default configuration:

- Model: `llama3.2`
- Server URL: `http://localhost:11434`

When Ollama is selected, document excerpts are sent to the local Ollama instance instead of Google.

---

## ⚙️ How It Works

The application follows a **Retrieval-Augmented Generation (RAG)** workflow.

### RAG Pipeline

1. **PDF Upload:** Users upload one or more PDF documents.
2. **Text Extraction:** PyPDF extracts text from individual PDF pages.
3. **Text Chunking:** Extracted text is divided into approximately 1,000-character chunks with 200-character overlap.
4. **Embedding Generation:** Sentence Transformers converts each chunk into a numerical vector.
5. **Vector Storage:** ChromaDB stores embeddings along with document metadata.
6. **Question Embedding:** The user's question is converted into an embedding.
7. **Similarity Search:** ChromaDB retrieves the most relevant document chunks.
8. **Relevance Filtering:** Weakly related results are filtered using a similarity threshold.
9. **Context Augmentation:** Relevant document excerpts are provided to the selected language model.
10. **Answer Generation:** Gemini or Ollama generates an answer using the retrieved context.
11. **Source Display:** The answer is displayed along with source filenames, page numbers, and retrieved text.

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
                   v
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
        Gemini (Default) / Ollama
                   |
                   v
            Generated Answer
                   |
                   v
              Answer + Sources
```

**Note:** Chunk overlap helps preserve context across chunk boundaries, while similarity filtering reduces unrelated content sent to the language model.

---

## 📁 Project Architecture

```text
rag-document-assistant/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # Streamlit interface and application flow
│   ├── config.py            # Environment variables and provider factory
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
├── README.md                # Project documentation
└── PROJECT_GUIDE.md         # Detailed architecture and maintenance guide
```

**Note:** The `documents/` and `chroma_db/` directories are generated when documents are processed. They are excluded from Git.

---

## 💻 Prerequisites

Before running the application, ensure you have:

- Windows operating system.
- Python 3.13 installed.
- VS Code or another code editor.
- Existing project virtual environment named `venv`.
- Google Gemini API key (default provider) or a local Ollama installation.
- Active internet connection for the initial embedding-model download and Gemini API requests.

**Important:** This project uses the existing `venv` directory. There is no need to create or replace the virtual environment.

---

## 🚀 Installation and Setup

### Step 1: Open the Project Directory

Open the VS Code terminal and navigate to the project directory.

```powershell
cd C:\proj_folder\rag-document-assistant
```

Replace the example path with your actual project location.

### Step 2: Verify the Virtual Environment

Check the installed Python version:

```powershell
.\venv\Scripts\python.exe --version
```

Check pip:

```powershell
.\venv\Scripts\python.exe -m pip --version
```

### Step 3: Install Dependencies

Install the required Python packages:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Verify Dependencies

Check for dependency conflicts:

```powershell
.\venv\Scripts\python.exe -m pip check
```

---

## 🔑 Environment Configuration

The application requires a Google Gemini API key for AI-powered responses when using the default provider.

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

### Security Notes

- Never hardcode API keys in Python source files.
- Never commit `.env` to GitHub.
- Keep `.env.example` free of real credentials.
- Ensure `.gitignore` excludes `.env`.

### Optional: Hugging Face Download Token

The public embedding model can be downloaded without authentication, but Hugging Face may rate-limit anonymous requests (HTTP 429). To authenticate model downloads locally, add a read token to `.env`:

```dotenv
HF_TOKEN=your-hugging-face-read-token
```

The token is optional. It is passed to the Sentence Transformers model loader and is never displayed in the app.

### Optional: Configure Ollama

To use Ollama instead of Gemini:

**1. Install and start Ollama.**

**2. Download the model.**

```powershell
ollama serve
ollama pull llama3.2
```

**3. Update the `.env` file.**

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

Gemini remains the default provider when `LLM_PROVIDER` is not configured.

To switch back to Gemini, set:

```dotenv
LLM_PROVIDER=gemini
```

The local embedding model and ChromaDB index remain unchanged when switching providers.

---

## ☁️ Streamlit Community Cloud Deployment

1. Push the project source to a GitHub repository. The repository root must contain `requirements.txt` and `app/__init__.py`.
2. In Streamlit Community Cloud, create an app from the repository and branch.
3. Set **Main file path** to `app/main.py`.
4. Add these values in the app's **Settings → Secrets**. Replace the placeholders with your credentials; never commit them to GitHub:

```toml
GOOGLE_API_KEY = "your-google-gemini-api-key"
HF_TOKEN = "your-hugging-face-read-token"
```

`GOOGLE_API_KEY` is required for Gemini. `HF_TOKEN` is optional but recommended if model downloads are rate-limited. The application reads these values from Streamlit Secrets; local environment variables and `.env` continue to work.

The embedding model downloads on first use and is cached for the running app process. HTTP 429 responses are rate limits from Hugging Face Hub, often caused by anonymous downloads. A valid read token can raise the limit, but cannot guarantee availability during a Hub outage or quota restriction.

### Community Cloud storage and privacy

Uploaded PDFs are stored under `documents/`, and the ChromaDB index is stored under `chroma_db/`. These are local files in the app container, not durable storage; they may be lost when the app restarts, sleeps, is rebuilt, or is redeployed. Users may need to upload and process PDFs again. Use an external object store and database if durable persistence is required.

The app has no authentication or per-user data isolation. A deployed app uses shared application storage, so do not upload private or sensitive documents to a publicly accessible instance. Add authentication and isolated storage before using it with multiple users or confidential data.

Ollama is intended for a local server; a Community Cloud instance normally cannot reach Ollama running on your own computer.

---

## ▶️ Running the Application

Run the following command from the project root directory:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\app\main.py
```

Once the application starts, Streamlit displays a local URL in the terminal.

Open the following URL in your browser:

```text
http://localhost:8501
```

**Note:** Using `python -m streamlit` ensures that Streamlit runs through the project's existing virtual environment.

---

## 📖 How to Use

Follow these steps to use the AI Document Assistant:

1. Open the application in your browser.
2. Navigate to the sidebar.
3. Upload one or more PDF documents.
4. Click **Process PDFs** to extract, chunk, embed, and index the documents.
5. Wait until document processing is completed.
6. Enter a question related to the uploaded PDFs.
7. Review the AI-generated answer.
8. Expand the **Sources** section to inspect supporting document excerpts and page numbers.
9. Use the **Remove** option to delete a document and its indexed chunks.
10. Use **Clear chat** to clear the current conversation without deleting uploaded documents.

---

## 💬 Example Questions

Users can ask questions based on the contents of their uploaded PDF documents.

Some example questions include:

- What is the main topic of this document?
- Summarize the first section.
- What is the deadline mentioned on page 3?
- List the key requirements.
- What action should a user take?
- Explain the important concepts discussed in this document.

If the uploaded documents do not contain sufficient relevant information, the application responds:

> I couldn't find the answer in the uploaded documents.

---

## 🧪 Testing

The project includes unit and end-to-end tests for the major application components.

Chat-model calls are mocked, so the test suite does not consume API quota or require an Ollama server.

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

The test suite covers:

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
- Provider errors and unsupported responses.
- Chroma metric mismatch and case-insensitive source replacement.
- Upload/index rollback and missing-file cleanup.
- Upload size and PDF page limits.

---

## 🛠️ Error Handling and Troubleshooting

### 1. Missing Gemini API Key

**Problem:** `GOOGLE_API_KEY is missing`.

**Solution:** Verify that `.env` exists in the project root and contains a valid API key.

### 2. Streamlit Cannot Import Application Modules

**Problem:** Python cannot locate modules inside the `app` directory.

**Solution:** Run Streamlit from the project root:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\app\main.py
```

On Community Cloud, use `app/main.py` as the main file path and ensure the selected Git branch contains the `app/` package, including `app/__init__.py`.

### 3. PDF Contains No Extractable Text

**Problem:** The uploaded PDF contains scanned pages or images instead of selectable text.

**Solution:** OCR support may be required to extract text from scanned documents.

### 4. Gemini API Request Failure

**Problem:** Gemini cannot generate a response.

**Solution:** Check the following:

- Google Gemini API key.
- Internet connection.
- Google AI Studio API usage limits.
- Available API quota.

### 5. Ollama Connection or Model Failure

**Problem:** The application cannot connect to Ollama or the configured model is missing.

**Solution:**

- Ensure `ollama serve` is running.
- Verify `OLLAMA_BASE_URL`.
- Download the configured model using `ollama pull <model>`.
- Set `LLM_PROVIDER=gemini` to switch back to Gemini.

### 6. Irrelevant or Missing Answers

**Problem:** The application cannot find relevant information or generates an insufficient answer.

**Solution:**

- Try asking a more specific question.
- Verify that the PDF was successfully processed.
- Check the extracted text and retrieval results.

Retrieval quality depends on the extracted text, chunking strategy, and similarity threshold.

### 7. Chroma Metric Mismatch

**Problem:** The application reports that the existing collection uses a metric other than `cosine`.

**Solution:** The local index may have been created using an incompatible distance metric, embedding model, or collection schema.

Back up or remove the local `chroma_db/` directory and re-process the PDFs.

**Warning:** Removing this directory requires rebuilding the index.

### 8. Duplicate Filename Differing Only by Case

**Problem:** Uploading `report.pdf` when `Report.pdf` already exists is rejected on Windows.

**Solution:** Use consistent filename casing for each document. Windows treats these filenames as the same file.

---

## 🔮 Future Enhancements

Potential improvements for future versions include:

- PDF preview with highlighted source passages.
- OCR support for scanned PDF documents.
- Configurable chunk size and overlap.
- User-selectable embedding models.
- Provider selection through the Streamlit sidebar.
- Support for additional document formats.
- Improved retrieval ranking and source citations.
- Authentication and user-specific document isolation.
- Docker-based deployment.
- Automated end-to-end browser testing.
- External persistent storage and user authentication for cloud deployments.

---

## 🎯 Project Goals

The primary goal of this project is to demonstrate how **Retrieval-Augmented Generation (RAG)** can be used to build a practical document question-answering system.

It combines:

- Document processing.
- Semantic search.
- Vector databases.
- Large Language Models (LLMs).

All these technologies work together to make information inside PDF documents easier to access, search, and understand.

---

## 👨‍💻 Built With

**Python · Streamlit · LangChain · ChromaDB · Sentence Transformers · Google Gemini · Ollama**

*AI Document Assistant – Making PDF information easier to find and understand.*#   R A G - d o c - a s s i s t a n t  
 #   R A G - d o c - a s s i s t a n t  
 #   R A G - d o c - a s s i s t a n t  
 