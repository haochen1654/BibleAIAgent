from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_doc(file_path):
    """_summary_

    Args:
        file_path (_type_): _description_

    Returns:
        _type_: _description_
    """
    loader = TextLoader(file_path)
    documents = loader.load()
    return documents


def split_text(file_path, chunk_size=500, chunk_overlap=50):
    """
    Split data text since LLM can't hanlde long text.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)

    docs = splitter.split_documents(load_doc(file_path))
    return docs
