from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class RetrievalResult:
    item_id: int
    rank: int | None  # 1-based position of the correct chunk, None if missed

    @property
    def hit(self) -> bool:
        return self.rank is not None


def find_rank(snippet: str, docs: list[Document]) -> int | None:
    for position, doc in enumerate(docs, start=1):
        if snippet in doc.page_content:
            return position
    return None


def hit_rate(results: list[RetrievalResult]) -> float:
    if not results:
        return 0.0
    return sum(r.hit for r in results) / len(results)


def mrr(results: list[RetrievalResult]) -> float:
    if not results:
        return 0.0
    return sum(1 / r.rank for r in results if r.rank) / len(results)