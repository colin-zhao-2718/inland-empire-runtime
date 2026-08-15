from inland_empire.logic import grounding
from inland_empire.tools.web_search import _decode_duckduckgo_href


def test_normalize_domain_www_case_and_garbage():
    assert grounding.normalize_domain("https://WWW.Example.COM/path") == "example.com"
    assert grounding.normalize_domain("https://example.com/path?q=1") == "example.com"
    # The netloc is lowercased and the ``www.`` prefix is stripped; a trailing
    # dot is left untouched (it is part of the parsed hostname).
    assert grounding.normalize_domain("https://example.com./path") == "example.com."
    assert grounding.normalize_domain("") == ""
    assert grounding.normalize_domain("garbage without scheme") == ""


def test_official_domain_candidates_known_entity(monkeypatch):
    monkeypatch.delenv("SEARCH_TRUSTED_DOMAINS", raising=False)
    candidates = grounding.official_domain_candidates("python list comprehension")
    assert "python.org" in candidates
    assert "docs.python.org" in candidates


def test_score_result_prefers_official_domain():
    item = {
        "title": "Python docs",
        "snippet": "the python language",
        "url": "https://docs.python.org/3/",
    }
    score, is_official = grounding.score_result(item, "python", ["python.org"])
    assert is_official is True
    assert score > 0


def test_source_tier_classifies():
    assert (
        grounding.source_tier({"url": "https://travel.state.gov/x"})
        == "tier1_official"
    )
    assert grounding.source_tier({"url": "https://www.reuters.com/x"}) == "tier2_news"
    assert grounding.source_tier({"url": "https://example.com/x"}) == "tier3_web"


def test_rerank_results_with_trust_official_wins_and_dedupes(monkeypatch):
    monkeypatch.delenv("SEARCH_TRUSTED_DOMAINS", raising=False)
    results = [
        {"title": "Blog", "url": "https://example.com/blog", "snippet": ""},
        {"title": "Official", "url": "https://docs.python.org/3/", "snippet": "python"},
        {"title": "Dup", "url": "https://docs.python.org/3/", "snippet": "python"},
    ]
    reranked = grounding.rerank_results_with_trust(results, "python", 5)
    urls = [r["url"] for r in reranked]
    assert urls == ["https://docs.python.org/3/", "https://example.com/blog"]
    assert reranked[0]["source_tag"] == "official"


def test_format_grounding_context_empty_results():
    assert grounding.format_grounding_context("query", []) == ""


def test_format_grounding_context_formats():
    text = grounding.format_grounding_context(
        "query",
        [
            {
                "title": "T",
                "url": "https://x.test",
                "snippet": "S",
                "source_tag": "official",
                "source_tier": "tier1_official",
            }
        ],
    )
    assert "[official] T (tier1_official)" in text
    assert "URL: https://x.test" in text
    assert "Snippet: S" in text


def test_decode_duckduckgo_href_uddg_param():
    href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpath"
    assert _decode_duckduckgo_href(href) == "https://example.com/path"


def test_decode_duckduckgo_href_missing_param_falls_back():
    assert _decode_duckduckgo_href("/l/?other=x") == ""
    assert _decode_duckduckgo_href("") == ""


def test_decode_duckduckgo_href_passthrough():
    assert (
        _decode_duckduckgo_href("https://example.com/direct")
        == "https://example.com/direct"
    )
