"""Regression tests added by the independent review of v0.1.0.

Each test pins a confirmed finding (or a previously untested claim) so the
fix cannot silently regress.
"""
from agent_cache_lab.caches import (ExactCache, SemanticCache, ToolResultCache,
                                    EmbeddingCache, RetrievalCache, KnowledgeBase)
from agent_cache_lab.embeddings import DeterministicEmbedder
from agent_cache_lab.kvsim import KVPrefixCacheSim
from agent_cache_lab.prefix import PromptPrefixAnalyzer


# Finding 1: the intent guard ignored action verbs — "track my delivery" and
# "cancel my delivery" share every intent noun, so the guard waved a wrong
# answer through at a loose threshold.
def test_intent_guard_distinguishes_action_verbs():
    emb = DeterministicEmbedder()
    for cached_q, wrong_q in [
        ("track my delivery", "cancel my delivery"),
        ("update my delivery address", "delete my delivery address"),
    ]:
        sc = SemanticCache(emb, threshold=0.5, use_intent_guard=True)
        sc.put("tenant-a", "v1", "m", cached_q, "CACHED-ANSWER")
        val, score = sc.get("tenant-a", "v1", "m", wrong_q)
        assert score >= 0.5  # the pair really is above threshold...
        assert val is None   # ...yet the guard must refuse it

def test_intent_guard_still_allows_same_action_paraphrase():
    emb = DeterministicEmbedder()
    sc = SemanticCache(emb, threshold=0.5, use_intent_guard=True)
    sc.put("tenant-a", "v1", "m", "cancel my order", "ORDER-ANSWER")
    val, _ = sc.get("tenant-a", "v1", "m", "cancel my order please")
    assert val == "ORDER-ANSWER"  # guard refuses intent changes, not rewordings


# Finding 2: ToolResultCache lowercased arg values when building the key, so
# case-sensitive args collided and the second call never ran.
def test_tool_cache_args_are_case_sensitive():
    tc = ToolResultCache(ttl_seconds=60, clock=lambda: 0.0)
    calls = []
    def fn(code):
        calls.append(code)
        return f"result-for-{code}"
    v1, h1 = tc.get_or_call("lookup", {"code": "ABC"}, {"tenant": "t"}, fn)
    v2, h2 = tc.get_or_call("lookup", {"code": "abc"}, {"tenant": "t"}, fn)
    assert (v1, h1) == ("result-for-ABC", False)
    assert (v2, h2) == ("result-for-abc", False)
    assert calls == ["ABC", "abc"]
    # ...while key ORDER in args still normalises to a hit.
    tc2 = ToolResultCache(ttl_seconds=60, clock=lambda: 0.0)
    tc2.get_or_call("lookup", {"a": 1, "b": 2}, {"tenant": "t"}, lambda a, b: "x")
    _, hit = tc2.get_or_call("lookup", {"b": 2, "a": 1}, {"tenant": "t"}, lambda a, b: "y")
    assert hit


# Finding 3: RetrievalCache failed OPEN — an empty access filter disabled the
# tenant check entirely and returned another tenant's document.
def test_retrieval_empty_access_filter_matches_nothing():
    emb = DeterministicEmbedder()
    kb = KnowledgeBase([("pub", "alpha beta", ("tenant-a", "tenant-b")),
                        ("secret", "eta theta secret", ("tenant-a",))])
    rc = RetrievalCache(kb, EmbeddingCache(emb))
    assert rc.search("eta theta", ()) == []
    # a real tenant filter still works both ways
    assert any(d == "secret" for d, _ in rc.search("eta theta", ("tenant-a",)))
    assert not any(d == "secret" for d, _ in rc.search("eta theta", ("tenant-b",)))


# Finding 4: exact-cache tenant isolation was asserted by a vacuous ternary in
# test_caches.py (fixed there too); pin it directly here.
def test_exact_cache_tenant_isolation():
    c = ExactCache()
    c.put("tenant-a", "q?", "A-ANSWER")
    assert c.get("tenant-b", "q?") is None
    assert c.get("tenant-a", "q?") == "A-ANSWER"


# Checklist item 6: LRU must evict the least-recently-USED block, not just any
# block — a refreshed block must survive eviction pressure.
def test_kv_lru_evicts_least_recently_used():
    sim = KVPrefixCacheSim(block_size=2, max_blocks=3, use_salt=True)
    sim.process("t", "a b c d")   # blocks: [ab], [abcd]      (2 cached)
    sim.process("t", "e f")       # block:  [ef]              (3 cached, full)
    r = sim.process("t", "a b")   # refresh [ab] -> [abcd] is now the LRU block
    assert r["hits"] == 1
    sim.process("t", "g h")       # new block must evict [abcd], NOT refreshed [ab]
    assert sim.process("t", "a b")["hits"] == 1        # refreshed block survived
    assert sim.process("t", "a b c d")["hits"] == 1    # only [ab] hits; [abcd] was evicted


# Checklist item 7: prefix-analyzer edge cases — identical prompts and an
# empty request list.
def test_prefix_analyzer_edge_cases():
    a = PromptPrefixAnalyzer(["s one two"], [["q a"], ["q a"]])  # identical requests
    res = a.compare()
    assert res["stable_first"]["first_difference_position"] == 5  # no diff: full length
    assert res["stable_first"]["shared_prefix_per_request"] == [0, 5]
    empty = PromptPrefixAnalyzer(["s"], [])
    assert empty.shared_prefix_len("stable_first") == []
    assert empty.compare()["stable_first"]["benefit_ratio"] == 0
    assert empty.first_difference("stable_first") is None
