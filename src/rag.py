from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from document import DocumentDAO


class RAGService:
    """Service layer for retrieval + generation."""

    def __init__(self, input_file_path: str, db_path: str, model: str = "gpt-4o-mini"):
        self.model = model
        self._dao = DocumentDAO(input_file_path)
        self._embedding = OpenAIEmbeddings()

        split_docs = [doc for doc in self._dao.split_text() if doc.page_content.strip()]
        self._db = (
            Chroma.from_documents(
                split_docs,
                self._embedding,
                persist_directory=db_path,
            )
            if split_docs
            else None
        )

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
