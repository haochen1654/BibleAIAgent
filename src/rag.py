from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from document import split_text


class RAG:
    """Simple RAG pipeline using Chroma + OpenAI"""

    def __init__(self, input_file_path, db_path):
        embedding = OpenAIEmbeddings()

        self.db = Chroma.from_documents(split_text(input_file_path),
                                        embedding,
                                        persist_directory=db_path)

    def create_qa(self, model="gpt-4o-mini"):
        retriever = self.db.as_retriever()

        llm = ChatOpenAI(model=model)

        qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        return qa
