import time
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from rag_app.evaluation.dataset import EvalItem
from rag_app.evaluation.generation_metrics import (
    JudgeVerdict,
    judge_correctness,
    judge_faithfulness,
    judge_refusal,
)
from rag_app.services.rag_service import RagService


@dataclass(frozen=True)
class GenerationResult:
    item_id: int
    answerable: bool
    answer: str
    correctness: JudgeVerdict | None
    faithfulness: JudgeVerdict | None
    refusal: JudgeVerdict | None


def evaluate_generation(
    rag_service: RagService,
    judge_llm: BaseChatModel,
    items: list[EvalItem],
    delay_seconds: float = 1.0,
) -> list[GenerationResult]:
    results = []
    for item in items:
        output = rag_service.ask(item.question)
        answer = output["answer"]
        context = "\n\n".join(output["sources"])

        if item.answerable:
            result = GenerationResult(
                item_id=item.id,
                answerable=True,
                answer=answer,
                correctness=judge_correctness(
                    judge_llm, item.question, item.reference_answer, answer
                ),
                faithfulness=judge_faithfulness(judge_llm, context, answer),
                refusal=None,
            )
        else:
            result = GenerationResult(
                item_id=item.id,
                answerable=False,
                answer=answer,
                correctness=None,
                faithfulness=None,
                refusal=judge_refusal(judge_llm, item.question, answer),
            )

        results.append(result)
        time.sleep(delay_seconds)
    return results