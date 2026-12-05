import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATASET_PATH = "eval/dataset.json"


@dataclass(frozen=True)
class EvalItem:
    id: int
    question: str
    reference_answer: str
    source_snippet: str | None
    answerable: bool


def load_dataset(path: str = DEFAULT_DATASET_PATH) -> list[EvalItem]:
    raw_items = json.loads(Path(path).read_text(encoding="utf-8"))
    items = [EvalItem(**raw) for raw in raw_items]

    for item in items:
        if item.answerable and not item.source_snippet:
            raise ValueError(
                f"Question {item.id} is answerable but has no source_snippet"
            )

    return items