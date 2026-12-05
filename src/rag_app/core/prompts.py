from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the question using only the "
            "context below. Read all of the context carefully, including tables "
            "and lines where a result and its reference range appear together. "
            "Say you don't know only if the answer is truly absent from the "
            "context.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rewrite the "
            "question so it can be understood without the chat history. "
            "Do NOT answer it. If it is already standalone, return it unchanged. "
            "Return only the rewritten question.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)