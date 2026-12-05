import json
import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_app.evaluation.judge_prompts import (
    CORRECTNESS_PROMPT,
    FAITHFULNESS_PROMPT,
    REFUSAL_PROMPT,
)


@dataclass(frozen=True)
class JudgeVerdict:
    score: int
    reason: str


def _parse_verdict(raw: str) -> JudgeVerdict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"Judge returned no JSON: {raw[:200]}")
    data = json.loads(match.group(0))
    score = int(data["score"])
    if score not in (0, 1):
        raise ValueError(f"Judge score must be 0 or 1, got {score}")
    return JudgeVerdict(score=score, reason=str(data.get("reason", "")))


def _judge(prompt: ChatPromptTemplate, llm: BaseChatModel, **inputs) -> JudgeVerdict:
    raw = (prompt | llm | StrOutputParser()).invoke(inputs)
    return _parse_verdict(raw)


def judge_faithfulness(llm: BaseChatModel, context: str, answer: str) -> JudgeVerdict:
    return _judge(FAITHFULNESS_PROMPT, llm, context=context, answer=answer)


def judge_correctness(
    llm: BaseChatModel, question: str, reference_answer: str, answer: str
) -> JudgeVerdict:
    return _judge(
        CORRECTNESS_PROMPT,
        llm,
        question=question,
        reference_answer=reference_answer,
        answer=answer,
    )


def judge_refusal(llm: BaseChatModel, question: str, answer: str) -> JudgeVerdict:
    return _judge(REFUSAL_PROMPT, llm, question=question, answer=answer)