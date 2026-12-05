import sys

from rag_app.core.vector_store import get_vector_store

term = sys.argv[1]
chunks = get_vector_store().get()["documents"]

for i, chunk in enumerate(chunks):
    if term in chunk:
        position = chunk.index(term)
        start = max(0, position - 100)
        print(f"--- chunk {i} ---")
        print(repr(chunk[start : position + 200]))