from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from collections.abc import Iterator

from rag_app.config import settings
from rag_app.core.prompts import RAG_PROMPT, REWRITE_PROMPT


class RagService:

    
    def __init__(self, vector_store: Chroma, llm: BaseChatModel) -> None:
        self.retriever = vector_store.as_retriever(
            search_kwargs={"k": settings.retrieval_k}
        )
        self.rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
        self.chain = RAG_PROMPT | llm | StrOutputParser()



    def ask(
        self, question: str, chat_history: list[BaseMessage] | None = None
    ) -> dict:
        history = chat_history or []
        standalone_question = self._rewrite(question, history)
        docs = self.retriever.invoke(standalone_question)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = self.chain.invoke(
            {"context": context, "question": standalone_question}
        )
        return {
            "answer": answer,
            "sources": [doc.page_content for doc in docs],
            "standalone_question": standalone_question,
        }


    
    def stream(
        self, question: str, chat_history: list[BaseMessage] | None = None
    ) -> Iterator[str]:
        history = chat_history or []
        standalone_question = self._rewrite(question, history)
        docs = self.retriever.invoke(standalone_question)
        context = "\n\n".join(doc.page_content for doc in docs)
        yield from self.chain.stream(
            {"context": context, "question": standalone_question}
        )



    def _rewrite(self, question: str, history: list[BaseMessage]) -> str:
        if not history:
            return question
        return self.rewrite_chain.invoke(
            {"question": question, "chat_history": history}
        )