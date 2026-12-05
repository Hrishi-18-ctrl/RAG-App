import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from rag_app.config import Settings
from rag_app.evaluation.dataset import EvalItem
from rag_app.evaluation.generation_evaluator import GenerationResult
from rag_app.evaluation.retrieval_metrics import RetrievalResult, hit_rate, mrr

RESULTS_DIR = "eval/results"


def _average(scores: list[int]) -> float | None:
    return round(sum(scores) / len(scores), 3) if scores else None


def build_report(
    settings: Settings,
    items: list[EvalItem],
    retrieval_results: list[RetrievalResult],
    generation_results: list[GenerationResult],
) -> dict:
    ranks = {r.item_id: r.rank for r in retrieval_results}

    questions = []
    for item, gen in zip(items, generation_results):
        questions.append(
            {
                "id": item.id,
                "question": item.question,
                "answerable": item.answerable,
                "retrieval_rank": ranks.get(item.id),
                "answer": gen.answer,
                "correctness": asdict(gen.correctness) if gen.correctness else None,
                "faithfulness": asdict(gen.faithfulness) if gen.faithfulness else None,
                "refusal": asdict(gen.refusal) if gen.refusal else None,
            }
        )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_k": settings.retrieval_k,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
        },
        "summary": {
            "hit_rate": round(hit_rate(retrieval_results), 3),
            "mrr": round(mrr(retrieval_results), 3),
            "correctness": _average(
                [g.correctness.score for g in generation_results if g.correctness]
            ),
            "faithfulness": _average(
                [g.faithfulness.score for g in generation_results if g.faithfulness]
            ),
            "refusal": _average(
                [g.refusal.score for g in generation_results if g.refusal]
            ),
        },
        "questions": questions,
    }


def save_report(
    report: dict, results_dir: str = RESULTS_DIR, label: str | None = None
) -> Path:
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{timestamp}-{label}.json" if label else f"{timestamp}.json"
    path = directory / name
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path