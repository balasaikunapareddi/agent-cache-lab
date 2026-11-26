"""CachedSupportAgent: pipeline exact -> semantic -> retrieval/embedding -> tool -> model."""
import re
from .prompts import SYSTEM_PROMPT, PROMPT_VERSION
from .caches import ExactCache, SemanticCache, EmbeddingCache, RetrievalCache, ToolResultCache
from .embeddings import DeterministicEmbedder
from .ledger import SavingsLedger
from .tools import OrderStore, TOOL_DEFINITIONS

DEFAULT_DOCS = [
    ("password", "Reset your password from Settings Security Reset Password and follow the email link.", ("tenant-a","tenant-b")),
    ("cancel-order", "Cancel an order from Orders page select order Cancel Order before it ships.", ("tenant-a","tenant-b")),
    ("cancel-sub", "Cancel a subscription from Billing Subscriptions Cancel Subscription at period end.", ("tenant-a","tenant-b")),
    ("refund", "Refunds are issued to the original payment method within five business days.", ("tenant-a","tenant-b")),
    ("tenant-a-secret", "Tenant A private discount code is A-SPECIAL pricing tier.", ("tenant-a",)),
]

def stub_model(question, context, tool_result=None):
    q=question.lower()
    if tool_result: return f"Order {tool_result['order_id']} is currently {tool_result['status']}."
    if "subscription" in q: return "To cancel a subscription: go to Billing > Subscriptions > Cancel Subscription. It stays active until the period ends."
    if "order" in q and "cancel" in q: return "To cancel an order: go to Orders, select the order, and choose Cancel Order before it ships."
    if "password" in q: return "To reset your password: go to Settings > Security > Reset Password and follow the email link."
    if "refund" in q: return "Refunds go to the original payment method within five business days."
    if context: return f"Based on the knowledge base: {context[0][1]}"
    return "I don't have that in the knowledge base."

class CachedSupportAgent:
    tool_definitions = TOOL_DEFINITIONS
    system_prompt = SYSTEM_PROMPT
    def __init__(self, embedder=None, model_fn=None, ledger=None, prompt_version=PROMPT_VERSION,
                 model_name="stub-model", data_version="v1", semantic_threshold=0.85):
        from .caches import KnowledgeBase
        self.embedder=embedder or DeterministicEmbedder()
        self.model_fn=model_fn or stub_model
        self.ledger=ledger or SavingsLedger()
        self.prompt_version=prompt_version; self.model_name=model_name; self.data_version=data_version
        self.exact=ExactCache(self.ledger, prompt_version=prompt_version, model=model_name, data_version=data_version)
        self.semantic=SemanticCache(self.embedder, self.ledger, threshold=semantic_threshold)
        self.kb=KnowledgeBase(DEFAULT_DOCS)
        self.emb_cache=EmbeddingCache(self.embedder, self.ledger)
        self.retrieval=RetrievalCache(self.kb, self.emb_cache, self.ledger)
        self.order_store=OrderStore()
        self.tool_cache=ToolResultCache(self.ledger)
        self.model_call_count=0
    def set_prompt_version(self, v):
        self.prompt_version=v; self.exact.prompt_version=v
    def set_data_version(self, v):
        self.data_version=v; self.exact.data_version=v
    def answer(self, tenant, question, user="user-1"):
        hit=self.exact.get(tenant, question)
        if hit is not None: return {"answer":hit,"source":"exact"}
        sval,_=self.semantic.get(tenant, self.prompt_version, self.model_name, question)
        if sval is not None:
            self.exact.put(tenant, question, sval); return {"answer":sval,"source":"semantic"}
        ctx=self.retrieval.search(question, access_filter=(tenant,))
        tool_result=None
        m=re.search(r"ORD-\d+", question, re.I)
        if m:
            tool_result,_=self.tool_cache.get_or_call("get_order_status",
                {"order_id": m.group(0).upper()}, {"tenant":tenant,"user":user},
                self.order_store.get_order_status)
        self.model_call_count+=1
        ans=self.model_fn(question, ctx, tool_result)
        self.ledger.record("model", False, unit="model calls")
        self.exact.put(tenant, question, ans)
        self.semantic.put(tenant, self.prompt_version, self.model_name, question, ans)
        return {"answer":ans,"source":"model","context":ctx,"tool_result":tool_result}

class LiteLLMModel:
    """Real model callable for the live path."""
    def __init__(self, model): self.model=model
    def __call__(self, question, context, tool_result=None):
        import litellm
        ctx="\n".join(t for _,t in (context or []))
        if tool_result: ctx+=f"\nTool result: {tool_result}"
        r=litellm.completion(model=self.model, messages=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":f"Context:\n{ctx}\n\nQuestion: {question}"}], temperature=0,
            drop_params=True)
        return r.choices[0].message.content
