import json
import sys
from pathlib import Path


def load(label):
    files = sorted(Path("eval/results").glob(f"*-{label}.json"))
    if not files:
        raise SystemExit(f"No report found for label '{label}'")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def score(question, key):
    verdict = question.get(key)
    return verdict["score"] if verdict else None


base, other = load(sys.argv[1]), load(sys.argv[2])

for b, o in zip(base["questions"], other["questions"]):
    changes = []
    if b["retrieval_rank"] != o["retrieval_rank"]:
        changes.append(f"rank {b['retrieval_rank']} -> {o['retrieval_rank']}")
    for key in ("correctness", "faithfulness", "refusal"):
        if score(b, key) != score(o, key):
            changes.append(f"{key} {score(b, key)} -> {score(o, key)}")
    if changes:
        print(f"\n[{o['id']}] {o['question']}")
        print("   " + "; ".join(changes))
        print(f"   answer now: {o['answer'][:200]}")