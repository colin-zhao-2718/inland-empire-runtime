"""Tests for sibling voice diversity (embedding similarity + budget helpers)."""

import pytest

from inland_empire.core.output_contract import (
    DEFAULT_SYNTHESIS_BUDGET,
    SynthesisBudget,
    paragraphs_within_budget,
    synthesis_budget,
    synthesis_needs_repair,
)
from inland_empire.core.voice_diversity import (
    cosine_similarity,
    max_pairwise_similarity,
    pairwise_conflicts,
)


class BucketEmbedding:
    """Deterministic fake embedding: shared chars => high similarity."""

    def embed_query(self, text: str) -> list[float]:
        buckets = [0.0] * 16
        for char in text:
            buckets[ord(char) % 16] += 1.0
        return buckets


def test_cosine_similarity_basics():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [1.0]) == 0.0


def test_pairwise_conflicts_detects_duplicate_texts():
    embed = BucketEmbedding()
    identical = ["灯塔的光在雾里。", "灯塔的光在雾里。"]
    conflicts = pairwise_conflicts(identical, threshold=0.8, embed_fn=embed.embed_query)
    assert len(conflicts) == 1
    i, j, sim = conflicts[0]
    assert (i, j) == (0, 1)
    assert sim >= 0.8

    distinct = ["先抓住唯一可验证的那条线。", "风从窗边吹进来，把窗帘吹得鼓起来。"]
    assert pairwise_conflicts(distinct, threshold=0.8, embed_fn=embed.embed_query) == []


def test_max_pairwise_similarity_returns_zero_for_fewer_than_two():
    embed = BucketEmbedding()
    assert max_pairwise_similarity(["只有一句。"], embed_fn=embed.embed_query) == 0.0


def test_embedding_failure_degrades_to_no_conflict(monkeypatch):
    def boom(text):
        raise RuntimeError("embedding down")

    monkeypatch.setattr(
        "inland_empire.core.voice_diversity.get_local_embedding_function", boom
    )
    assert pairwise_conflicts(["a", "b"]) == []
    assert max_pairwise_similarity(["a", "b"]) == 0.0


def test_short_input_gets_compact_budget():
    budget = synthesis_budget("zh", input_text="你好")
    assert budget.min_units == 80
    assert budget.max_units == 160
    assert budget.min_paragraphs == 1
    assert budget.max_paragraphs == 2


def test_complex_input_keeps_full_budget():
    budget = synthesis_budget(
        "zh",
        input_text="现在适合去伊朗旅游吗？",
        needs_background=True,
    )
    assert budget == DEFAULT_SYNTHESIS_BUDGET
    assert budget.min_units == 250


def test_english_short_input_budget():
    budget = synthesis_budget("en", input_text="hi")
    assert budget.min_units == 40
    assert budget.max_units == 80


def test_paragraphs_within_budget():
    compact = synthesis_budget("zh", input_text="你好")
    assert paragraphs_within_budget("只有一段。", compact)
    assert paragraphs_within_budget("第一段。\n\n第二段。", compact)
    assert not paragraphs_within_budget(
        "第一段。\n\n第二段。\n\n第三段。", compact
    )
    assert paragraphs_within_budget(
        "第一段。\n\n第二段。", DEFAULT_SYNTHESIS_BUDGET
    )


def test_synthesis_needs_repair_uses_dynamic_budget():
    compact = SynthesisBudget(80, 160, 40, 80, 1, 2)
    assert synthesis_needs_repair("太短了。", "zh", compact)
    assert not synthesis_needs_repair("词。" * 90, "zh", compact)
    assert synthesis_needs_repair("词。" * 200, "zh", compact)
