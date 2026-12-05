import sys

from rag_app.core.llm import get_llm
from rag_app.core.vector_store import get_vector_store
from rag_app.services.rag_service import RagService

question = sys.argv[1]
times = int(sys.argv[2])

service = RagService(get_vector_store(), get_llm())
for i in range(1, times + 1):
    answer = service.ask(question)["answer"]
    print(f"[{i}] {answer[:200]}")