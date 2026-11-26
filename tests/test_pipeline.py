from agent_cache_lab import CachedSupportAgent, SavingsLedger

def test_pipeline_exact_then_semantic():
    a=CachedSupportAgent()
    r1=a.answer("tenant-a","How do I reset my password?"); assert r1["source"]=="model" and a.model_call_count==1
    r2=a.answer("tenant-a","How do I reset my password?"); assert r2["source"]=="exact" and a.model_call_count==1
    r3=a.answer("tenant-a","How do I reset my password please?"); assert r3["source"] in ("semantic","model")
    # semantic hit expected with offline embedder (high token overlap)
    assert r3["source"]=="semantic" and a.model_call_count==1

def test_pipeline_near_miss_not_served():
    a=CachedSupportAgent()
    a.answer("tenant-a","cancel my order")
    before=a.model_call_count
    r=a.answer("tenant-a","cancel my subscription")
    assert r["source"]=="model" and a.model_call_count==before+1
    assert "subscription" in r["answer"].lower() and "Orders, select" not in r["answer"]

def test_tenant_isolation_end_to_end():
    a=CachedSupportAgent()
    ra=a.answer("tenant-a","How do I reset my password?")
    rb=a.answer("tenant-b","How do I reset my password?")
    assert rb["source"]=="model"  # B never gets A's cached answer
    # retrieval isolation: tenant-a-only doc never in B's context
    rb2=a.answer("tenant-b","Tenant A private discount code pricing")
    ctx_text=" ".join(t for _,t in rb2.get("context",[]))
    assert "A-SPECIAL" not in ctx_text

def test_prompt_version_bump_invalidates_exact():
    a=CachedSupportAgent()
    a.answer("tenant-a","How do I reset my password?"); a.set_prompt_version("v2")
    r=a.answer("tenant-a","How do I reset my password?"); assert r["source"]=="model"

def test_ledger_accounting():
    led=SavingsLedger(); a=CachedSupportAgent(ledger=led)
    a.answer("tenant-a","How do I reset my password?"); a.answer("tenant-a","How do I reset my password?")
    s=led.summary(); assert s["exact"]["hits"]>=1 and s["exact"]["lookups"]>=2
    assert "exact" in led.render_table()

def test_tool_through_agent_and_version_bump():
    a=CachedSupportAgent()
    r1=a.answer("tenant-a","What is the status of ORD-100?"); assert "processing" in r1["answer"]
    assert a.order_store.call_count==1
    a.order_store.set_status("ORD-100","shipped")
    # new wording avoids exact/semantic hit, tool cache still hits within TTL
    r2=a.answer("tenant-a","Please check ORD-100 status now today"); assert a.order_store.call_count==1
    a.tool_cache.tool_version="v2"
    r3=a.answer("tenant-a","Please check ORD-100 status right now please"); assert a.order_store.call_count==2 and "shipped" in r3["answer"]
