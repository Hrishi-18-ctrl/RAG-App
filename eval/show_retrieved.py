import sys

from rag_app.core.vector_store import get_vector_store

question = sys.argv[1]
docs = get_vector_store().as_retriever(search_kwargs={"k": 4}).invoke(question)

for rank, doc in enumerate(docs, start=1):
    print(f"--- retrieved {rank} ---")
    print(repr(doc.page_content))