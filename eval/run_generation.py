from rag_app.core.llm import get_llm
from rag_app.core.vector_store import get_vector_store
from rag_app.evaluation.dataset import load_dataset
from rag_app.evaluation.generation_evaluator import evaluate_generation
from rag_app.services.rag_service import RagService

items = load_dataset()
llm = get_llm()
results = evaluate_generation(RagService(get_vector_store(), llm), llm, items)

for item, r in zip(items, results):
    print(f"\n[{r.item_id}] {item.question}")
    print(f"    answer: {r.answer[:150]}")
    for name in ("correctness", "faithfulness", "refusal"):
        verdict = getattr(r, name)
        if verdict:
            print(f"    {name}: {verdict.score} ({verdict.reason})")

def rate(scores):
    return round(sum(scores) / len(scores), 3) if scores else None

print("\n=== Summary ===")
print("correctness :", rate([r.correctness.score for r in results if r.correctness]))
print("faithfulness:", rate([r.faithfulness.score for r in results if r.faithfulness]))
print("refusal     :", rate([r.refusal.score for r in results if r.refusal]))