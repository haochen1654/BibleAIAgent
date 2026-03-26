# Public Utilities

## `DocumentDAO` (`src/document.py`)
- `load_doc()`: Loads source text from the configured file path.
- `split_text(chunk_size=500, chunk_overlap=50)`: Splits source text into retrievable chunks.

## `RAGService` (`src/rag.py`)
- `create_qa()`: Builds a RetrievalQA pipeline from the local vector store.
- `answer(query)`: Returns an answer for a user question using retrieval + LLM generation.

## `AgentController` (`src/agent.py`)
- `run_cli()`: Runs the interactive command-line agent loop.
