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

- **LLM:** Groq (`openai/gpt-oss-120b`)
- **Embeddings:** HuggingFace `BAAI/bge-small-en-v1.5` (runs locally)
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

## Evaluation

The `rag_app.evaluation` package measures retrieval and generation separately, using a golden dataset of 16 questions (12 answerable, 4 unanswerable, to test refusals).

```bash
uv run python -m rag_app.evaluation.runner --label my-run
uv run python -m rag_app.evaluation.runner --retrieval-only   # no LLM calls
```

- **Retrieval:** hit rate and MRR, using exact-match source snippets (no LLM needed).
- **Generation:** correctness, faithfulness, and refusal accuracy, scored 0 or 1 by an LLM judge.

### Retrieval experiments (16-question dataset)

| Chunk size | Embedder          | k   | Hit rate | MRR   |
| ---------- | ----------------- | --- | -------- | ----- |
| 1000       | all-MiniLM-L6-v2  | 4   | 0.833    | 0.653 |
| 1000       | all-MiniLM-L6-v2  | 6   | 1.0      | 0.688 |
| 500        | all-MiniLM-L6-v2  | 4   | 1.0      | 0.660 |
| 500        | bge-small-en-v1.5 | 4   | 1.0      | 0.778 |

### Findings

- Large chunks hurt: a table of antibiotics diluted the chunk that named the organism, so retrieval missed it at chunk size 1000. Raising `k` to 6 only recovered it at the last rank. Chunk size 500 fixed it at rank 1.
- Switching the embedder to bge-small gave the biggest MRR gain, mainly on questions about numbers inside lab tables.
- One question failed about 40% of the time even at temperature 0, although retrieval was correct. Softening the refusal instruction in the prompt fixed it (5 of 5 on a repeat test, and two clean full runs) without hurting refusals on unanswerable questions.
- The dataset is small and has hit a ceiling (all generation metrics at 1.0), so it can no longer separate good configurations from better ones. It needs harder questions.

The defaults in `config.py` use the best configuration: chunk size 500, overlap 100, bge-small-en-v1.5, k=4.

### Try the evaluation yourself

The repo includes a small sample document and an example dataset so you can run the evaluation end to end. (The dataset used for the experiments above is built from private documents and is not included.)

```bash
uv run python -m rag_app.cli ingest samples/springboot.txt
uv run python eval/check_snippets.py eval/example_dataset.json
uv run python -m rag_app.evaluation.runner --retrieval-only --dataset eval/example_dataset.json
uv run python -m rag_app.evaluation.runner --dataset eval/example_dataset.json --label demo
```

- The first command indexes the sample file.
- The second verifies every `source_snippet` appears in a stored chunk, which catches PDF quirks like ligatures before they skew the scores.
- The third reports retrieval metrics only, with no LLM calls.
- The fourth runs the full evaluation (needs your Groq key) and saves a report in `eval/results/`.

A dataset is a JSON list. Each entry has `question`, `reference_answer`, `source_snippet` (an exact phrase from the passage holding the answer, or `null`), and `answerable`. Unanswerable questions test that the bot says it doesn't know.

## Known limitations

- Chat history is stored in memory and resets when the server restarts.
- No automated tests yet.
- Page headers and footers are indexed along with the content, which wastes retrieval slots.
- Evaluation scores come from one small dataset and one LLM that both generates and judges.
