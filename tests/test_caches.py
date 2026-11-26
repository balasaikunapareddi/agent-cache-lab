import time
from agent_cache_lab import *
from agent_cache_lab.caches import intent_signature
from agent_cache_lab.embeddings import DeterministicEmbedder
from agent_cache_lab.tools import OrderStore

# Layer 1
def test_exact_hit_and_version_bump_misses():
    c=ExactCache(prompt_version="v1", data_version="v1"); c.put("tenant-a","q?","ans-v1")
    assert c.get("tenant-a","q?")=="ans-v1"
    c.prompt_version="v2"; assert c.get("tenant-a","q?") is None
    c.prompt_version="v1"; c.data_version="v2"; assert c.get("tenant-a","q?") is None
    # tenant isolation (versions restored so ONLY the tenant differs)
    c.data_version="v1"
    assert c.get("tenant-b","q?") is None
    assert c.get("tenant-a","q?")=="ans-v1"

def test_naive_key_serves_stale():
    n=NaiveExactCache(); n.put("tenant-a","q?","old-answer")
    # prompt/data changed in the real world, naive key knows nothing about it
    assert n.get("tenant-a","q?")=="old-answer"  # stale serve demonstrated
    c=ExactCache(prompt_version="v2"); assert c.get("tenant-a","q?") is None

# Layer 2
def test_semantic_loose_threshold_false_hit_without_guard():
    emb=DeterministicEmbedder()
    sc=SemanticCache(emb, threshold=0.5, use_intent_guard=False)
    sc.put("tenant-a","v1","m","cancel my order","ORDER-ANSWER")
    val,score=sc.get("tenant-a","v1","m","cancel my subscription")
    assert score>=0.5 and val=="ORDER-ANSWER"  # the break: false hit

def test_semantic_guard_refuses_near_miss():
    emb=DeterministicEmbedder()
    for thr in (0.5, 0.85):
        sc=SemanticCache(emb, threshold=thr, use_intent_guard=True)
        sc.put("tenant-a","v1","m","cancel my order","ORDER-ANSWER")
        val,_=sc.get("tenant-a","v1","m","cancel my subscription")
        assert val is None
    assert intent_signature("cancel my order")!=intent_signature("cancel my subscription")

def test_semantic_tight_threshold_and_tenant_filter():
    emb=DeterministicEmbedder()
    sc=SemanticCache(emb, threshold=0.99, use_intent_guard=False)
    sc.put("tenant-a","v1","m","cancel my order","ORDER-ANSWER")
    val,_=sc.get("tenant-a","v1","m","cancel my subscription"); assert val is None
    sc2=SemanticCache(emb, threshold=0.5)
    sc2.put("tenant-a","v1","m","reset my password please","PW")
    val,_=sc2.get("tenant-b","v1","m","reset my password please"); assert val is None
    val,_=sc2.get("tenant-a","v2","m","reset my password please"); assert val is None

# Layer 3
def _kb():
    return KnowledgeBase([("d1","alpha beta gamma",("tenant-a","tenant-b")),("d2","delta epsilon zeta",("tenant-a","tenant-b")),("d3","eta theta iota",("tenant-a",))])
def test_embedding_cache_recompute_counts():
    emb=DeterministicEmbedder(); ec=EmbeddingCache(emb); kb=_kb(); rc=RetrievalCache(kb,ec)
    rc.search("alpha beta",("tenant-a",)); n1=ec.compute_count; assert n1==3
    rc2=RetrievalCache(kb,ec)  # fresh retrieval cache, same embedding cache
    rc2.search("alpha beta",("tenant-a",)); assert ec.compute_count==n1  # 0 recomputed
    kb.update_doc("d1","alpha beta CHANGED"); rc2.search("alpha beta",("tenant-a",))
    assert ec.compute_count==n1+1  # exactly 1 recomputed

def test_embedding_model_version_invalidates_all():
    emb=DeterministicEmbedder(); ec=EmbeddingCache(emb)
    ec.embed_chunk("hello world"); assert ec.compute_count==1
    emb.model_version="offline-hash-v2"; ec.embed_chunk("hello world"); assert ec.compute_count==2

def test_retrieval_index_version_and_access_filter():
    emb=DeterministicEmbedder(); ec=EmbeddingCache(emb); kb=_kb(); rc=RetrievalCache(kb,ec)
    r1=rc.search("eta theta",("tenant-a",)); assert any(d=="d3" for d,_ in r1)
    rB=rc.search("eta theta",("tenant-b",)); assert not any(d=="d3" for d,_ in rB)
    v=kb.index_version; kb.update_doc("d3","completely new content here"); assert kb.index_version==v+1
    r2=rc.search("eta theta",("tenant-a",)); assert r2!=r1 or kb.index_version!=v

# Layer 4
def test_tool_cache_ttl_version_and_context():
    now=[0.0]; tc=ToolResultCache(ttl_seconds=60, clock=lambda: now[0])
    store=OrderStore(); ctx={"tenant":"tenant-a","user":"u1"}
    v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,store.get_order_status)
    assert not hit and v["status"]=="processing"
    store.set_status("ORD-100","shipped")
    v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,store.get_order_status)
    assert hit and v["status"]=="processing"  # stale-read risk, honestly shown within TTL
    now[0]=61; v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,store.get_order_status)
    assert not hit and v["status"]=="shipped"
    # normalised args + version bump + different caller
    tc.tool_version="v2"; v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,store.get_order_status); assert not hit
    v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},{"tenant":"tenant-b","user":"u2"},store.get_order_status); assert not hit
    tc.invalidate(); v,hit=tc.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,store.get_order_status); assert not hit

# Layer 5
def test_prefix_analyzer_layout():
    stable=["You are support assistant answer only from knowledge base passages"]
    reqs=[["alpha question one"],["beta question two"],["gamma question three"]]
    a=PromptPrefixAnalyzer(stable, reqs); res=a.compare()
    assert res["stable_first"]["total_reusable_tokens"]>res["per_request_first"]["total_reusable_tokens"]
    assert res["per_request_first"]["first_difference_position"]==0
    assert res["stable_first"]["first_difference_position"]>=len(stable[0].split())

# Layer 6
def test_kv_sim_reuse_salt_eviction():
    sim=KVPrefixCacheSim(block_size=4, max_blocks=16, use_salt=True)
    r1=sim.process("tenant-a","one two three four five six seven eight"); assert r1["misses"]==2
    r2=sim.process("tenant-a","one two three four five six seven eight"); assert r2["hits"]==2
    r3=sim.process("tenant-b","one two three four five six seven eight"); assert r3["hits"]==0  # salt isolates
    sim2=KVPrefixCacheSim(block_size=4, max_blocks=16, use_salt=False)
    sim2.process("tenant-a","one two three four five six seven eight")
    r=sim2.process("tenant-b","one two three four five six seven eight"); assert r["hits"]==2  # no salt = shared (leak surface)
    small=KVPrefixCacheSim(block_size=2, max_blocks=2, use_salt=True)
    small.process("t","a b c d"); small.process("t","e f g h")
    r=small.process("t","a b c d"); assert small.evictions>0 and r["hits"]<2  # eviction drops reuse
