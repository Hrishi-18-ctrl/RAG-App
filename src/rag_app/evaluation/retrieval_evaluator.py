from langchain_chroma import Chroma

from rag_app.evaluation.dataset import EvalItem
from rag_app.evaluation.retrieval_metrics import RetrievalResult, find_rank


def evaluate_retrieval(
    vector_store: Chroma, items: list[EvalItem], k: int
) -> list[RetrievalResult]:
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    results = []
    for item in items:
        if not item.answerable:
            continue
        docs = retriever.invoke(item.question)
        results.append(RetrievalResult(item.id, find_rank(item.source_snippet, docs)))
    return results