from pathlib import Path
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


class DocumentDAO:
    """DAO layer for loading and splitting source documents."""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load_doc(self) -> List[Document]:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Document not found: {self.file_path}")

        loader = TextLoader(str(self.file_path), encoding="utf-8")
        return loader.load()

    def split_text(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> List[Document]:
        """Split long documents into chunks for retrieval."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return splitter.split_documents(self.load_doc())
