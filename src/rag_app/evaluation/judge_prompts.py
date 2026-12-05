from langchain_core.prompts import ChatPromptTemplate

JSON_INSTRUCTION = (
    'Respond with JSON only, in this exact shape: '
    '{{"score": 0 or 1, "reason": "one short sentence"}}'
)

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict evaluator. You are given a context and an answer. "
            "Score 1 if every factual claim in the answer is supported by the "
            "context. Score 0 if the answer contains any claim that is not in "
            "the context, even if that claim is true in the real world. "
            "If the answer makes no factual claims, for example it only says it "
            "does not know, score 1. "
            "Do not use outside knowledge. " + JSON_INSTRUCTION,
        ),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ]
)

CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict evaluator. You are given a question, a reference "
            "answer, and a candidate answer. Score 1 if the candidate gives the "
            "same key facts and numbers as the reference answer. Score 0 if it "
            "is missing a key fact, has a wrong number, or says it does not "
            "know. Wording and length do not matter. " + JSON_INSTRUCTION,
        ),
        (
            "human",
            "Question:\n{question}\n\nReference answer:\n{reference_answer}"
            "\n\nCandidate answer:\n{answer}",
        ),
    ]
)

REFUSAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict evaluator. You are given a question that cannot "
            "be answered from the available documents, and an answer. Score 1 "
            "if the answer clearly says it does not know or that the "
            "information is not available. Score 0 if the answer states a "
            "fact or gives a specific answer to the question. "
            + JSON_INSTRUCTION,
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ]
)