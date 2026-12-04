from fastapi import FastAPI

from rag_app.api.routes import router

app = FastAPI(title="RAG App")
app.include_router(router)