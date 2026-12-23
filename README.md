# Human 1.0 RAG · 修行语料问答

最小可用的 RAG（检索增强生成）服务：把 Markdown 语料切分、向量化、检索，拼装成带引用的问答 prompt。语料来自 human 1.0 修行系列文章（止观、业力、采样温度、诵经、本尊消融、认知架构）。

## 管线

```
Markdown 语料
  → 按标题切分（过长按句号再切，≤400 字/块）
  → BGE 中文 embedding（fastembed 本地 ONNX，无 API 依赖）
  → numpy 余弦相似度检索 top-k
  → 分数阈值过滤（<0.35 视为无命中，明确拒答不编造）
  → 拼装带 [编号] 引用的 prompt，交给任意 LLM 生成
```

## 实测检索（示例语料 6 块）

| 问题 | Top-1 命中 | 分数 |
| --- | --- | --- |
| 业力是命运吗 | 业力：权重不是命运 | 0.667 |
| 为什么要诵经 | 诵经：重复输入的工程学 | 0.562 |
| 采样温度太低会怎样 | 采样温度与正知正念 | 0.683 |
| 怎么做红烧肉 | 无命中（最高 0.304，低于阈值拒答） | — |

## 运行

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=. .venv/bin/pytest -q
PYTHONPATH=. .venv/bin/uvicorn app.main:app --port 8002
```

首次启动自动下载 BGE-small-zh 模型（约 100 MB）并加载 `corpus/` 下的 Markdown。

## 接口

- `GET /health` 状态与已索引块数
- `POST /ingest` 传入 Markdown 文本，增量入库
- `POST /ask` 传问题，返回命中片段（含分数）与拼装好的引用 prompt

## 设计取舍

- **向量库**：语料小（百级块）时 numpy 余弦检索足够，接口形状与 FAISS/Chroma 一致，规模上来平替，不提前引入重型依赖
- **embedding 本地跑**：fastembed ONNX 推理，无 API key、无调用成本、数据不出本机
- **拒答优先**：阈值以下不硬凑答案，RAG 的可信度来自「不知道就说不知道」
- **生成层解耦**：服务只负责检索与 prompt 拼装，生成可接任意 LLM，避免绑定单一厂商
