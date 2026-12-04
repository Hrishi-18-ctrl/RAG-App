# RAG App

![UI](docs/screenshot.png)

Chat with your documents. A conversational RAG (Retrieval-Augmented Generation) app built with a layered structure: FastAPI backend, CLI, and a Streamlit UI.

## Features

- Ingest `.txt`, `.pdf`, and `.docx` files
- Idempotent ingestion (re-ingesting the same file doesn't create duplicates)
- Conversational memory: follow-up questions are rewritten into standalone questions
- Streaming answers token by token
- Three interfaces over the same core: CLI, REST API, Streamlit UI

## Tech stack

- **LLM:** Groq (`llama-3.3-70b-versatile`)
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (runs locally)
- **Vector store:** ChromaDB (persistent, local)
- **Framework:** LangChain
- **Backend:** FastAPI + Uvicorn
- **UI:** Streamlit

## Project structure

```
src/rag_app/
├── config.py        # settings loaded from .env
├── cli.py           # ingest / ask / chat commands
├── main.py          # FastAPI entry point
├── core/            # LLM, embeddings, vector store, prompts
├── loaders/         # file type selection (.txt, .pdf, .docx)
├── services/        # IngestionService, RagService, ChatHistoryStore
└── api/             # schemas (DTOs) and routes (controller)
ui/app.py            # Streamlit client
```

## Setup

1. Clone the repo and install dependencies (requires [uv](https://docs.astral.sh/uv/)):

   ```bash
   git clone https://github.com/Hrishi-18-ctrl/rag-app.git
   cd rag-app
   uv sync
   ```

2. Create a `.env` file in the project root:

   ```
   GROQ_API_KEY=your-key-here
   ```

   Get a free key at [console.groq.com](https://console.groq.com).

## Usage

### CLI

```bash
uv run python -m rag_app.cli ingest data/yourfile.pdf
uv run python -m rag_app.cli ask "What is this document about?"
uv run python -m rag_app.cli chat
```

### API and UI

Start the backend:

```bash
uv run uvicorn rag_app.main:app --reload
```

Interactive API docs are at http://127.0.0.1:8000/docs. Endpoints:

| Method | Path          | Description                                 |
| ------ | ------------- | ------------------------------------------- |
| POST   | `/ingest`     | Upload a file to index                      |
| POST   | `/ask`        | Ask a question (JSON response with sources) |
| POST   | `/ask/stream` | Ask a question (streamed plain text)        |

Send a `session_id` with a question to enable conversation memory.

In a second terminal, start the UI:

```bash
uv run streamlit run ui/app.py
```

Then open http://localhost:8501.

## Known limitations

- Chat history is stored in memory and resets when the server restarts.
- Editing a file and re-ingesting it leaves the old chunks in the store.
- No automated tests yet.
