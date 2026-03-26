from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


class DocumentDAO:
    """DAO layer for loading and splitting source documents."""
    SPLIT_STRATEGY_ID = "verse_group_3_5_v1"

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load_doc(self) -> List[Document]:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Document not found: {self.file_path}")

        loader = TextLoader(str(self.file_path), encoding="utf-8")
        return loader.load()

    def _is_heading(self, line: str) -> bool:
        tokens = line.strip().split()
        if not tokens:
            return False
        if len(tokens) > 4:
            return False
        return all(token[:1].isupper() for token in tokens if token)

    def _chunk_sizes(self, total_verses: int) -> List[int]:
        """Build chunk sizes targeting 3-5 verses (mostly 4)."""
        sizes: List[int] = []
        remaining = total_verses
        while remaining > 0:
            if remaining <= 5:
                sizes.append(remaining)
                break
            if remaining in (6, 7):
                sizes.append(3)
            elif remaining == 8:
                sizes.append(4)
            else:
                sizes.append(4)
            remaining -= sizes[-1]
        return sizes

    def split_text(self) -> List[Document]:
        """Split source text by verse and group verses into 3-5 verse chunks."""
        source_docs = self.load_doc()
        chunked_docs: List[Document] = []

        for source_doc in source_docs:
            lines = [
                line.strip() for line in source_doc.page_content.splitlines()
            ]
            verses: List[tuple[str, str]] = []
            current_heading = ""

            for line in lines:
                if not line:
                    continue
                if self._is_heading(line):
                    current_heading = line
                    continue
                verses.append((line, current_heading))

            if not verses:
                continue

            sizes = self._chunk_sizes(len(verses))
            cursor = 0
            for size in sizes:
                verse_group = verses[cursor:cursor + size]
                cursor += size
                text = " ".join(
                    verse_text for verse_text, _ in verse_group).strip()
                if not text:
                    continue

                headings = [heading for _, heading in verse_group if heading]
                metadata = dict(source_doc.metadata)
                metadata["verse_count"] = len(verse_group)
                if headings:
                    metadata["book"] = headings[-1]

                chunked_docs.append(
                    Document(page_content=text, metadata=metadata))

        return chunked_docs

    def split_strategy_id(self) -> str:
        """Expose split methodology signature for index cache validation."""
        return self.SPLIT_STRATEGY_ID
