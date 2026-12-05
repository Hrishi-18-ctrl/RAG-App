import json

from rag_app.core.vector_store import get_vector_store

with open("eval/dataset.json", encoding="utf-8") as f:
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