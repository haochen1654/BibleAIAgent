# Public Utilities

## `DocumentDAO` (`src/document.py`)
- `load_doc()`: Loads source text from the configured file path.
- `split_text()`: Splits source text by verse and groups verses into retrievable 3-5 verse chunks.

## `RAGService` (`src/rag.py`)
- `create_qa()`: Builds a RetrievalQA pipeline from the local vector store.
- `answer(query)`: Returns an answer for a user question using retrieval + LLM generation.
- Index caching: Reuses existing `chroma_db` when source file hash and `DocumentDAO.split_strategy_id()` match; rebuilds automatically when either changes.

## `AgentController` (`src/agent.py`)
- `ask(question)`: Validates user input and returns an answer from the agent.
- `run_cli()`: Runs the interactive command-line loop.

## `AgentHttpController` (`src/app.py`)
- `GET /health`: Service health endpoint.
- `POST /v1/ask`: Receives `{ "question": "..." }` and returns `{ "answer": "..." }`.
