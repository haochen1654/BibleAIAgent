from langchain.tools import Tool
from langchain.agents import initialize_agent
from langchain_openai import ChatOpenAI
from rag import RAG
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv


def doc_search(query):
    rag = RAG("data/sample.txt", "./chroma_db")
    return rag.create_qa().run(query)


load_dotenv()

memory = ConversationBufferMemory(return_messages=True)

tools = [Tool(name="DocumentSearch", func=doc_search, description="用于查询文档内容")]

llm = ChatOpenAI(model="gpt-4o-mini")

agent = initialize_agent(tools,
                         llm,
                         memory=memory,
                         agent="zero-shot-react-description",
                         verbose=True)

# 8️⃣ CLI loop
print("🤖 AI Agent Ready! Type 'exit' to quit.\n")

while True:
    user_input = input("Ask: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    response = agent.run(user_input)
    print("\nAnswer:", response)
    print("-" * 50)
