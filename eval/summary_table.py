import json
from pathlib import Path

rows = []
for path in sorted(Path("eval/results").glob("*.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    config, summary = report["config"], report["summary"]
    label = path.stem.split("-", 2)[-1]
    rows.append(
        (
            path.stem[:15],
            label,
            len(report["questions"]),
            config["chunk_size"],
            config["retrieval_k"],
            config["embedding_model"].split("/")[-1],
            summary["hit_rate"],
            summary["mrr"],
            summary["correctness"],
            summary["faithfulness"],
            summary["refusal"],
        )
    )

header = "| run | label | qs | chunk | k | embedder | hit | mrr | corr | faith | refusal |"
print(header)
print("|" + "---|" * 11)
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")