#!/usr/bin/env python3
"""Deterministic demo: stub model + offline embedder. Prints PASS/FAIL per check."""
import sys
sys.path.insert(0, "src")
from agent_cache_lab import CachedSupportAgent, PromptPrefixAnalyzer, KVPrefixCacheSim
from agent_cache_lab.caches import SemanticCache
from agent_cache_lab.embeddings import DeterministicEmbedder

fails=[]
def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}: {name}"); 
    if not cond: fails.append(name)

a=CachedSupportAgent()
r1=a.answer("tenant-a","How do I reset my password?"); check("first ask is a model call", r1["source"]=="model")
r2=a.answer("tenant-a","How do I reset my password?"); check("verbatim repeat is an exact hit", r2["source"]=="exact")
r3=a.answer("tenant-a","How do I reset my password please?"); check("reworded ask is a semantic hit", r3["source"]=="semantic")

# semantic near-miss: loose threshold false hit vs guard
emb=DeterministicEmbedder()
loose=SemanticCache(emb, threshold=0.5, use_intent_guard=False)
loose.put("tenant-a","v1","m","cancel my order","ORDER-ANSWER")
v,_=loose.get("tenant-a","v1","m","cancel my subscription")
check("loose threshold WITHOUT guard false-hits the near-miss (the break)", v=="ORDER-ANSWER")
r=a.answer("tenant-a","cancel my order"); check("cancel order answered by model", r["source"]=="model")
before=a.model_call_count
r=a.answer("tenant-a","cancel my subscription")
check("near-miss correctly REFUSED by guard (model called, subscription answer)", r["source"]=="model" and a.model_call_count==before+1 and "subscription" in r["answer"].lower())

a.set_prompt_version("v2")
r=a.answer("tenant-a","How do I reset my password?"); check("prompt-version bump invalidates exact cache", r["source"]=="model")

# retrieval invalidation on doc change
idx=a.kb.index_version; res_before=a.retrieval.search("password reset email link",("tenant-a",))
a.kb.update_doc("password","Reset your password via the NEW self-service portal link only.")
check("document change bumps index_version", a.kb.index_version==idx+1)
res_after=a.retrieval.search("password reset email link",("tenant-a",))
check("document change invalidates cached retrieval results", res_after!=res_before or "NEW" in " ".join(t for _,t in res_after))

# tool cache + version bump
r=a.answer("tenant-a","What is the status of ORD-100?"); c1=a.order_store.call_count
check("tool called once for order status", c1>=1 and "processing" in r["answer"])
ctx={"tenant":"tenant-a","user":"user-1"}
_,hit1=a.tool_cache.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,a.order_store.get_order_status)
_,hit2=a.tool_cache.get_or_call("get_order_status",{"order_id":"ORD-100"},ctx,a.order_store.get_order_status)
check("tool-result cache hit within TTL (no extra store call)", hit2 and a.order_store.call_count==c1)
a.order_store.set_status("ORD-100","shipped"); a.tool_cache.tool_version="v2"
r=a.answer("tenant-a","Please check ORD-100 status right now please")
check("tool version bump forces a fresh call (sees shipped)", a.order_store.call_count==c1+1 and "shipped" in r["answer"])

# Layer 5 analyzer
stable=["You are support assistant answer only from knowledge base passages provided below"]
reqs=[["question alpha one"],["question beta two"],["question gamma three"]]
res=PromptPrefixAnalyzer(stable, reqs).compare()
print(f"Prefix analyzer: stable-first reusable={res['stable_first']['total_reusable_tokens']} tokens (benefit {res['stable_first']['benefit_ratio']}), per-request-first reusable={res['per_request_first']['total_reusable_tokens']} (benefit {res['per_request_first']['benefit_ratio']}), first-diff stable={res['stable_first']['first_difference_position']} vs per-request={res['per_request_first']['first_difference_position']}")
check("stable-first layout reuses far more prefix", res["stable_first"]["total_reusable_tokens"]>res["per_request_first"]["total_reusable_tokens"])

# Layer 6 KV sim
sim=KVPrefixCacheSim(block_size=4, max_blocks=4, use_salt=True)
sim.process("tenant-a","one two three four five six seven eight")
r=sim.process("tenant-a","one two three four five six seven eight"); check("KV sim: same-tenant reuse", r["hits"]==2)
r=sim.process("tenant-b","one two three four five six seven eight"); check("KV sim: cache_salt isolates tenant B", r["hits"]==0)
sim.process("tenant-a","alpha bravo charlie delta echo foxtrot golf hotel")
check("KV sim: eviction under pressure recorded", sim.evictions>0)
print(f"KV sim: hits={sim.hits} misses={sim.misses} evictions={sim.evictions} hit_rate={sim.hit_rate:.0%}")

print("\n=== Savings ledger ===")
print(a.ledger.render_table())
s=a.ledger.summary()
check("ledger shows hits at multiple layers", sum(1 for v in s.values() if v["hits"]>0)>=3)
print(f"\n{'ALL CHECKS PASSED' if not fails else 'FAILURES: '+str(fails)}")
sys.exit(1 if fails else 0)
