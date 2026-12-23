from app.rag import chunk_markdown, build_prompt


def test_chunk_by_title():
    chunks = chunk_markdown("# 甲\n内容一。\n\n# 乙\n内容二。")
    assert [c["title"] for c in chunks] == ["甲", "乙"]


def test_chunk_long_splits():
    chunks = chunk_markdown("# 长\n" + "句。" * 300, max_chars=100)
    assert len(chunks) > 1 and all(len(c["text"]) <= 110 for c in chunks)


def test_prompt_with_citations():
    p = build_prompt("什么是业力", [{"title": "业力", "text": "权重。", "score": 0.9}])
    assert "[1]" in p and "不要编造" in p


def test_prompt_no_hits_refuses():
    assert "无法回答" in build_prompt("无关问题", [])
