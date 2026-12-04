import argparse

from rag_app.core.llm import get_llm
from rag_app.core.vector_store import get_vector_store
from rag_app.services.ingestion_service import IngestionService
from rag_app.services.rag_service import RagService
from langchain_core.messages import AIMessage, HumanMessage

def ingest(file_path: str) -> None:
    service = IngestionService(get_vector_store())
    count = service.ingest(file_path)
    print(f"Ingested {count} chunks from {file_path}")


def ask(question: str) -> None:
    service = RagService(get_vector_store(), get_llm())
    result = service.ask(question)
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources ({len(result['sources'])} chunks retrieved):")
    for i, source in enumerate(result["sources"], start=1):
        print(f"\n[{i}] {source[:200]}...")


def chat() -> None:
    service = RagService(get_vector_store(), get_llm())
    history = []
    print("Chat started. Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = service.ask(question, history)
        print(f"[searched for: {result['standalone_question']}]")
        print(f"Bot: {result['answer']}\n")
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=result["answer"]))



def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-app")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a text file")
    ingest_parser.add_argument("file_path", help="Path to the text file")

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", help="Your question in quotes")

    subparsers.add_parser("chat", help="Start an interactive chat")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest(args.file_path)
    elif args.command == "ask":
        ask(args.question)
    elif args.command == "chat":
        chat()


if __name__ == "__main__":
    main()