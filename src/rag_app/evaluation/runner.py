import argparse

from rag_app.config import settings
from rag_app.core.llm import get_llm
from rag_app.core.vector_store import get_vector_store
from rag_app.evaluation.dataset import DEFAULT_DATASET_PATH, load_dataset
from rag_app.evaluation.generation_evaluator import evaluate_generation
from rag_app.evaluation.report import build_report, save_report
from rag_app.evaluation.retrieval_evaluator import evaluate_retrieval
from rag_app.evaluation.retrieval_metrics import hit_rate, mrr
from rag_app.services.rag_service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-eval")
    parser.add_argument("--label", help="Name for this run, used in the report file name")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip LLM calls and report retrieval metrics only",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help="Path to the dataset JSON file",
    )
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    vector_store = get_vector_store()

    if args.retrieval_only:
        results = evaluate_retrieval(vector_store, items, settings.retrieval_k)
        for r in results:
            print(r)
        print(f"\nhit_rate: {round(hit_rate(results), 3)}")
        print(f"mrr:      {round(mrr(results), 3)}")
        return

    llm = get_llm()

    print(f"Evaluating {len(items)} questions (k={settings.retrieval_k})...")
    retrieval_results = evaluate_retrieval(vector_store, items, settings.retrieval_k)
    generation_results = evaluate_generation(
        RagService(vector_store, llm), llm, items
    )

    report = build_report(settings, items, retrieval_results, generation_results)
    path = save_report(report, label=args.label)

    print("\n=== Summary ===")
    for name, value in report["summary"].items():
        print(f"{name:<13}: {value}")
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    main()