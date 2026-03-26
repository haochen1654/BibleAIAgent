from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import initialize_agent
from langchain.memory import ConversationBufferMemory
from langchain.tools import Tool
from langchain_openai import ChatOpenAI

from rag import RAGService


class AgentController:
    """Controller layer for Bible QA interactions."""

    def __init__(self) -> None:
        base_dir = Path(__file__).resolve().parent
        load_dotenv(dotenv_path=base_dir / ".env")

        self._rag_service = RAGService(
            input_file_path=str(base_dir / "data" / "bible-niv.txt"),
            db_path=str(base_dir / "chroma_db"),
            model="gpt-4o-mini",
        )
        self._memory = ConversationBufferMemory(return_messages=True)
        self._agent = self._build_agent()

    def _build_agent(self):
        tools = [
            Tool(
                name="DocumentSearch",
                func=self._doc_search,
                description=
                "Search and answer from the local Bible knowledge file.",
            )
        ]
        llm = ChatOpenAI(model="gpt-4o-mini")
        return initialize_agent(
            tools=tools,
            llm=llm,
            memory=self._memory,
            agent="zero-shot-react-description",
            verbose=False,
        )

    def _doc_search(self, query: str) -> str:
        return self._rag_service.answer(query)

    def ask(self, question: str) -> str:
        normalized = (question or "").strip()
        if not normalized:
            raise ValueError("Question is required.")
        return self._agent.run(normalized)

    def run_cli(self) -> None:
        print("Bible AI Agent is ready. Type 'exit' to quit.\n")
        while True:
            user_input = input("Ask: ").strip()

            if user_input.lower() in ["exit", "quit"]:
                print("Bye.")
                return
            if not user_input:
                continue

            response = self.ask(user_input)
            print(f"\nAnswer: {response}")
            print("-" * 50)


if __name__ == "__main__":
    AgentController().run_cli()
