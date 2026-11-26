#!/usr/bin/env python3
"""LIVE test: real LiteLLM chat + real embeddings. Asserts on STATE, not wording.

Run with the standard key harness, e.g.:
  GEMINI_API_KEY=... LLM_MODEL=gemini/gemini-3.5-flash-lite python scripts/live_test.py
Keys come from env (GEMINI_API_KEY / GOOGLE_API_KEY). EMBEDDING_MODEL optional.
"""
import os, sys
sys.path.insert(0, "src")
# LiteLLM reads GEMINI_API_KEY; mirror GOOGLE_API_KEY if only that is set.
if not os.environ.get("GEMINI_API_KEY") and os.environ.get("GOOGLE_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
assert os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"), "GEMINI_API_KEY/GOOGLE_API_KEY required"

from agent_cache_lab import CachedSupportAgent
from agent_cache_lab.agent import LiteLLMModel
from agent_cache_lab.embeddings import LiteLLMEmbedder

model = os.environ.get("LLM_MODEL", "gemini/gemini-3.5-flash-lite")
emb_model = os.environ.get("EMBEDDING_MODEL", "gemini/gemini-embedding-001")
embedder = LiteLLMEmbedder(emb_model)
agent = CachedSupportAgent(embedder=embedder, model_fn=LiteLLMModel(model),
                           model_name=model, semantic_threshold=0.80)
fails = []
def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}: {name}")
    if not cond: fails.append(name)

q = "How do I reset my password?"
r1 = agent.answer("tenant-a", q)
check("1st ask: model called once", r1["source"] == "model" and agent.model_call_count == 1)
r2 = agent.answer("tenant-a", q)
check("verbatim repeat: exact hit, no new model call", r2["source"] == "exact" and agent.model_call_count == 1)
r3 = agent.answer("tenant-a", "How do I reset my password please?")
check("reworded ask: semantic hit, no new model call", r3["source"] == "semantic" and agent.model_call_count == 1)
# Seed the near-miss pair explicitly, then ask the variant.
r_seed = agent.answer("tenant-a", "cancel my order")
check("near-miss seed: order question answered by model (pair is cached)",
      r_seed["source"] == "model")
# Prove the guard — not the threshold — is what will refuse the variant: probe
# the semantic cache directly. It must report the pair ABOVE threshold yet
# still return no value; if the score were below threshold, the refusal below
# would prove nothing about the guard and this check fails loudly.
probe_val, probe_score = agent.semantic.get("tenant-a", agent.prompt_version,
                                            agent.model_name, "cancel my subscription")
check("near-miss pair is above threshold yet refused (guard engaged, not threshold luck)",
      probe_val is None and probe_score >= agent.semantic.threshold)
before = agent.model_call_count
r4 = agent.answer("tenant-a", "cancel my subscription")
check("near-miss: NOT served cached order answer (guard holds, model called)",
      r4["source"] == "model" and agent.model_call_count == before + 1)
print("\nCache stats:", agent.ledger.summary())
print("Model calls:", agent.model_call_count)
print("ALL LIVE CHECKS PASSED" if not fails else f"FAILURES: {fails}")
sys.exit(1 if fails else 0)
