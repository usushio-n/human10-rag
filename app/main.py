import os

from fastapi import FastAPI
from pydantic import BaseModel

from .rag import VectorIndex, build_prompt, chunk_markdown

app = FastAPI(title="Human 1.0 RAG", version="0.1.0")
index = VectorIndex()
CORPUS_DIR = os.environ.get("CORPUS_DIR", "corpus")


@app.on_event("startup")
def load_corpus():
    if os.path.isdir(CORPUS_DIR):
        index.load_dir(CORPUS_DIR)


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class IngestRequest(BaseModel):
    markdown: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(index.chunks)}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    chunks = chunk_markdown(req.markdown)
    return {"added": len(chunks), "total": index.add(chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    hits = [h for h in index.search(req.question, req.top_k) if h["score"] >= 0.35]
    return {"hits": hits, "prompt": build_prompt(req.question, hits)}
