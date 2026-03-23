from langchain.tools import Tool


def doc_search(qa, query):
    return qa.run(query)


def get_tools():
    tools = [
        Tool(name="DocumentSearch", func=doc_search, description="用于查询文档内容")
    ]
    return tools
