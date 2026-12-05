import json
import sys

from rag_app.core.vector_store import get_vector_store

dataset_path = sys.argv[1] if len(sys.argv) > 1 else "eval/dataset.json"

with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

chunks = get_vector_store().get()["documents"]
print("chunks in store:", len(chunks))

for item in dataset:
    if not item["answerable"]:
        print(f"{item['id']:>2} SKIPPED (unanswerable)")
        continue
    matches = [c for c in chunks if item["source_snippet"] in c]
    status = "OK     " if matches else "MISSING"
    print(f"{item['id']:>2} {status} ({len(matches)} chunks)  {item['source_snippet']}")