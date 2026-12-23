"""最小 RAG 管线：切分 -> embedding -> 向量检索 -> 带引用拼装。

embedding 用 fastembed 本地 ONNX 模型（BGE 中文小模型），无 API 依赖；
向量库用 numpy 余弦相似度，语料规模小的时候不需要 FAISS/Chroma，
接口形状与向量库一致，规模上来可平替。
"""
import re
from pathlib import Path

import numpy as np


def chunk_markdown(text: str, max_chars: int = 400) -> list[dict]:
    """按标题切分，过长段落再按句号切。"""
    chunks, title, buf = [], "未命名", []
    def flush():
        body = "\n".join(buf).strip()
        while len(body) > max_chars:
            cut = body.rfind("。", 0, max_chars) + 1 or max_chars
            chunks.append({"title": title, "text": body[:cut].strip()})
            body = body[cut:].strip()
        if body:
            chunks.append({"title": title, "text": body})
    for line in text.splitlines():
        if line.startswith("# "):
            flush(); buf = []; title = line[2:].strip()
        else:
            buf.append(line)
    flush()
    return [c for c in chunks if c["text"]]


class VectorIndex:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name)
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def add(self, chunks: list[dict]) -> int:
        vecs = self._embed([c["title"] + "\n" + c["text"] for c in chunks])
        self.chunks.extend(chunks)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        return len(self.chunks)

    def load_dir(self, path: str) -> int:
        total = 0
        for f in sorted(Path(path).glob("*.md")):
            total = self.add(chunk_markdown(f.read_text(encoding="utf-8")))
        return total

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if self.vectors is None:
            return []
        q = self._embed([query])[0]
        scores = self.vectors @ q
        idx = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in idx]


def build_prompt(question: str, hits: list[dict]) -> str:
    """拼装带引用的问答 prompt，交给任意 LLM 生成；无命中时明确拒答。"""
    if not hits:
        return f"问题：{question}\n语料中无相关内容，请直接说明无法回答，不要编造。"
    ctx = "\n\n".join(f"[{i+1}] 《{h['title']}》{h['text']}" for i, h in enumerate(hits))
    return (f"只根据以下语料回答问题，引用时标注 [编号]，语料没有的不要编造。\n\n"
            f"{ctx}\n\n问题：{question}")
