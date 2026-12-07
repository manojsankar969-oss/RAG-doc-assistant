# AI Document Assistant – RAG-Based PDF Chatbot

An intelligent PDF question-answering application built using **Python, Streamlit, LangChain, ChromaDB, Sentence Transformers, and Google Gemini**, with optional local AI support through Ollama.

The application allows users to upload multiple PDF documents and ask questions about their contents through an interactive chat interface.

Using **Retrieval-Augmented Generation (RAG)**, it retrieves relevant information from uploaded documents and generates context-aware answers.

## ✨ Features

- Upload and process multiple PDF documents.
- Validate PDF files, filenames, sizes, and page limits.
- Extract text while preserving page numbers.
- Split documents into smaller overlapping text chunks.
- Generate embeddings using Sentence Transformers.
- Store and retrieve embeddings using ChromaDB.
- Ask questions using Google Gemini or local Ollama.
- Display source filenames, page numbers, and retrieved text.
- Manage uploaded documents and remove processed files.
- Maintain session-based chat history.
- Handle invalid PDFs, missing API keys, and provider errors.
- Prevent duplicate document chunks and support index rollback.
- Filter irrelevant search results before generating answers.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Streamlit | Web interface |
| LangChain | Document processing and LLM integration |
| PyPDF | PDF text extraction |
| Sentence Transformers | Embedding generation |
| ChromaDB | Vector database |
| Google Gemini | AI response generation |
| Ollama | Optional local AI |
| python-dotenv | Environment configuration |

### Models Used

**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`

- Runs locally after initial download.
- Generates 384-dimensional embeddings.
- Supports semantic similarity search.

**Default Language Model:** `gemini-3.5-flash-lite`

**Optional Local Model:** `llama3.2` through Ollama.

## ⚙️ How It Works

The application follows a Retrieval-Augmented Generation (RAG) workflow.

1. Upload PDF documents.
2. Extract text using PyPDF.
3. Split text into chunks of approximately 1,000 characters with 200-character overlap.
4. Generate embeddings using Sentence Transformers.
5. Store embeddings in ChromaDB.
6. Convert the user's question into an embedding.
7. Retrieve relevant document chunks using similarity search.
8. Filter weakly related results.
9. Send relevant context to Gemini or Ollama.
10. Generate an answer based on the retrieved documents.
11. Display the answer with source references.

### RAG Architecture

```text
       USER
         |
         v
     Upload PDF
         |
         v
   Text Extraction
         |
         v
    Text Chunking
         |
         v
 Embedding Generation
         |
         v
      ChromaDB
         |
         v
   User Question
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
  Context Retrieval
         |
         v
  Gemini / Ollama
         |
         v
  Generated Answer
         |
         v
    Answer + Sources
```

## 📁 Project Structure

```text
rag-document-assistant/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── pdf_reader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   └── document_manager.py
│
├── documents/
├── chroma_db/
│
├── tests/
│   ├── test_chunking.py
│   ├── test_config.py
│   ├── test_embeddings.py
│   ├── test_gemini.py
│   ├── test_pdf_reader.py
│   ├── test_rag_pipeline.py
│   └── test_vector_store.py
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_GUIDE.md
```

**Note:** The `documents/` and `chroma_db/` directories are generated during application use and excluded from Git.

## 💻 Prerequisites

- Windows operating system.
- Python 3.13.
- VS Code or another code editor.
- Existing project virtual environment (`venv`).
- Google Gemini API key or Ollama installation.
- Internet connection for initial model download and Gemini requests.

## 🚀 Installation and Setup

### 1. Open the Project

```powershell
cd C:\proj_folder\rag-document-assistant
```

Replace the path with your actual project location.

### 2. Verify Python

```powershell
.\venv\Scripts\python.exe --version
```

### 3. Install Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Check Dependencies

```powershell
.\venv\Scripts\python.exe -m pip check
```

## 🔑 Environment Configuration

### Google Gemini API Key

1. Visit https://aistudio.google.com/apikey
2. Generate a Gemini API key.
3. Copy `.env.example` to `.env` if `.env
