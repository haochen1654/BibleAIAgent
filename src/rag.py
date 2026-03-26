import hashlib
import json
import shutil
from pathlib import Path

from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from document import DocumentDAO


class RAGService:
    """Service layer for retrieval + generation."""

    def __init__(self,
                 input_file_path: str,
                 db_path: str,
                 model: str = "gpt-4o-mini"):
        self.model = model
        self._dao = DocumentDAO(input_file_path)
        self._embedding = OpenAIEmbeddings()
        self._db_path = Path(db_path)
        self._meta_path = self._db_path / "index_meta.json"

        signature = self._build_signature()
        if self._can_reuse_cache(signature):
            self._db = Chroma(
                persist_directory=str(self._db_path),
                embedding_function=self._embedding,
            )
            return

        split_docs = [
            doc for doc in self._dao.split_text() if doc.page_content.strip()
        ]

        if self._db_path.exists():
            shutil.rmtree(self._db_path)
        self._db_path.mkdir(parents=True, exist_ok=True)

        self._db = (Chroma.from_documents(
            split_docs,
            self._embedding,
            persist_directory=str(self._db_path),
        ) if split_docs else None)

        signature["chunk_count"] = len(split_docs)
        self._meta_path.write_text(
            json.dumps(signature, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    def _build_signature(self) -> dict:
        source_hash = hashlib.sha256(
            self._dao.file_path.read_bytes()).hexdigest()
        return {
            "source_path": str(self._dao.file_path.resolve()),
            "source_sha256": source_hash,
            "split_strategy_id": self._dao.split_strategy_id(),
        }

    def _can_reuse_cache(self, signature: dict) -> bool:
        if not self._meta_path.exists():
            return False
        if not (self._db_path / "chroma.sqlite3").exists():
            return False
        try:
            cached = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return (cached.get("source_sha256") == signature["source_sha256"] and
                cached.get("split_strategy_id")
                == signature["split_strategy_id"] and
                cached.get("source_path") == signature["source_path"])

    def create_qa(self) -> RetrievalQA:
        if self._db is None:
            raise ValueError("No retrievable document content is available.")

        retriever = self._db.as_retriever()
        llm = ChatOpenAI(model=self.model)
        return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    def answer(self, query: str) -> str:
        if self._db is None:
            return "No document content found. Please add content to src/data/sample.txt first."

        qa = self.create_qa()
        return qa.run(query)
