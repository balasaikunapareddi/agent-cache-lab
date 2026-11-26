"""Layers 1-4: Exact, Semantic, Embedding/Retrieval, Tool-result caches."""
import hashlib, json, time
from .embeddings import cosine
from .ledger import SavingsLedger

def _h(s): return hashlib.sha256(s.encode()).hexdigest()

# ---------- Layer 1: Exact ----------
class ExactCache:
    """Key = input hash + prompt_version + model + output settings + data_version + tenant."""
    def __init__(self, ledger=None, prompt_version="v1", model="stub", output_settings="temp=0", data_version="v1"):
        self.store={}; self.ledger=ledger or SavingsLedger()
        self.prompt_version=prompt_version; self.model=model
        self.output_settings=output_settings; self.data_version=data_version
    def key(self, tenant, text):
        return _h("|".join([tenant, text.strip().lower(), self.prompt_version, self.model, self.output_settings, self.data_version]))
    def get(self, tenant, text):
        k=self.key(tenant,text); v=self.store.get(k)
        self.ledger.record("exact", v is not None, work_skipped=len(v.split()) if v else 0)
        return v
    def put(self, tenant, text, value): self.store[self.key(tenant,text)]=value

class NaiveExactCache:
    """UNSAFE DEMO ONLY: key on input alone — serves stale answers after prompt/data changes."""
    def __init__(self): self.store={}
    def get(self, tenant, text): return self.store.get(_h(text.strip().lower()))
    def put(self, tenant, text, value): self.store[_h(text.strip().lower())]=value

# ---------- Layer 2: Semantic ----------
INTENT_WORDS={"order","subscription","password","refund","address","invoice","delivery","account","plan"}
# Action verbs flip meaning as surely as intent nouns do: "track my delivery"
# vs "cancel my delivery" share every intent noun but need different answers.
ACTION_WORDS={"cancel","delete","remove","update","change","reset","track","add","create","close","replace","enable","disable"}
def intent_signature(text):
    toks=set(text.lower().replace("?"," ").split())
    # normalise tokens to alphanumerics
    import re; toks={re.sub(r'[^a-z0-9]','',t) for t in toks}
    return frozenset(toks & (INTENT_WORDS | ACTION_WORDS))

class SemanticCache:
    def __init__(self, embedder, ledger=None, threshold=0.85, use_intent_guard=True):
        self.embedder=embedder; self.ledger=ledger or SavingsLedger()
        self.threshold=threshold; self.use_intent_guard=use_intent_guard
        self.entries=[]  # dicts: emb, value, tenant, prompt_version, model, question
    def put(self, tenant, prompt_version, model, question, value):
        self.entries.append(dict(emb=self.embedder.embed(question), value=value,
            tenant=tenant, prompt_version=prompt_version, model=model, question=question))
    def get(self, tenant, prompt_version, model, question):
        qemb=self.embedder.embed(question)
        best=None; best_score=-1
        for e in self.entries:
            if e["tenant"]!=tenant or e["prompt_version"]!=prompt_version or e["model"]!=model: continue
            s=cosine(qemb, e["emb"])
            if s>best_score: best_score=s; best=e
        hit=False; value=None
        if best is not None and best_score>=self.threshold:
            if self.use_intent_guard and intent_signature(question)!=intent_signature(best["question"]):
                hit=False  # guard: near-identical wording, different intent -> refuse
            else:
                hit=True; value=best["value"]
        self.ledger.record("semantic", hit, work_skipped=len(value.split()) if value else 0)
        return (value, best_score) if best is not None else (None, 0.0)

# ---------- Layer 3: Embedding + Retrieval ----------
class EmbeddingCache:
    """Key = chunk hash + embedding model version."""
    def __init__(self, embedder, ledger=None):
        self.embedder=embedder; self.ledger=ledger or SavingsLedger()
        self.store={}; self.compute_count=0
    @property
    def model_version(self): return getattr(self.embedder,"model_version","v1")
    def embed_chunk(self, chunk_text):
        k=_h(chunk_text+"|"+self.model_version)
        if k in self.store:
            self.ledger.record("embedding", True, work_skipped=1, unit="embedding calls"); return self.store[k]
        self.ledger.record("embedding", False, unit="embedding calls")
        v=self.embedder.embed(chunk_text); self.store[k]=v; self.compute_count+=1; return v

class KnowledgeBase:
    def __init__(self, docs):  # docs: list of (doc_id, text, allowed_tenants tuple)
        self.docs={d[0]: {"text":d[1],"tenants":tuple(d[2])} for d in docs}
        self.index_version=1
    def chunks(self): return [(did, d["text"], d["tenants"]) for did,d in self.docs.items()]
    def update_doc(self, doc_id, new_text):
        self.docs[doc_id]["text"]=new_text; self.index_version+=1

class RetrievalCache:
    """Key = query + index_version + caller's access filter."""
    def __init__(self, kb, emb_cache, ledger=None):
        self.kb=kb; self.emb_cache=emb_cache; self.ledger=ledger or SavingsLedger(); self.store={}
    def key(self, query, access_filter):
        return _h(query.strip().lower()+"|"+str(self.kb.index_version)+"|"+str(tuple(sorted(access_filter))))
    def search(self, query, access_filter, top_k=2):
        k=self.key(query, access_filter)
        if k in self.store:
            self.ledger.record("retrieval", True, work_skipped=1, unit="retrieval searches"); return self.store[k]
        self.ledger.record("retrieval", False, unit="retrieval searches")
        from .embeddings import cosine
        qemb=self.emb_cache.embedder.embed(query)
        scored=[]
        for did, text, tenants in self.kb.chunks():
            # Fail closed: an empty access filter matches NOTHING, not everything.
            if not set(access_filter) & set(tenants): continue
            cemb=self.emb_cache.embed_chunk(text)
            scored.append((cosine(qemb,cemb), did, text))
        scored.sort(reverse=True)
        result=[(did,text) for _,did,text in scored[:top_k] if _>0]
        # if all zero overlap, return top_k anyway for stub determinism? keep only positive
        self.store[k]=result; return result

# ---------- Layer 4: Tool result ----------
class ToolResultCache:
    """Key = tool + normalised args + tool version + caller context. TTL-bounded."""
    def __init__(self, ledger=None, ttl_seconds=60, tool_version="v1", clock=time.monotonic):
        self.store={}; self.ledger=ledger or SavingsLedger()
        self.ttl=ttl_seconds; self.tool_version=tool_version; self.clock=clock
    def key(self, tool, args, caller_context):
        # Normalise key ORDER only — never lowercase values: arg values can be
        # case-sensitive, and folding case would collide distinct calls.
        norm=json.dumps(args, sort_keys=True)
        return _h("|".join([tool, norm, self.tool_version, str(sorted(caller_context.items()))]))
    def get_or_call(self, tool, args, caller_context, fn):
        k=self.key(tool,args,caller_context); now=self.clock()
        if k in self.store:
            val, ts = self.store[k]
            if now-ts < self.ttl:
                self.ledger.record("tool", True, work_skipped=1, unit="tool calls"); return val, True
        self.ledger.record("tool", False, unit="tool calls")
        val=fn(**args); self.store[k]=(val,now); return val, False
    def invalidate(self): self.store.clear()
