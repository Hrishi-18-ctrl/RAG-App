import json
import sys
from pathlib import Path

label = sys.argv[1]
files = sorted(Path("eval/results").glob(f"*-{label}.json"))
if not files:
    raise SystemExit(f"No report found for label '{label}'")
report = json.loads(files[-1].read_text(encoding="utf-8"))

print("config:", report["config"])

for q in report["questions"]:
    failed = [
        key
        for key in ("correctness", "faithfulness", "refusal")
        if q.get(key) and q[key]["score"] == 0
    ]
    if failed:
        print(f"\n[{q['id']}] {q['question']}")
        print(f"   retrieval rank: {q['retrieval_rank']}")
        print(f"   answer: {q['answer']}")
        for key in failed:
            print(f"   {key}: 0 ({q[key]['reason']})")