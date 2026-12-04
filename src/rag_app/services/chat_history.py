from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ChatHistoryStore:
    def __init__(self, max_messages: int = 6) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}
        self.max_messages = max_messages

    def get(self, session_id: str) -> list[BaseMessage]:
        return list(self._sessions.get(session_id, []))

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))
        self._sessions[session_id] = history[-self.max_messages:]