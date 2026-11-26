# agent-cache-lab

**The pain:** agent bills explode because every request recomputes everything — the same questions are re-answered, the same chunks re-embedded, the same tools re-called. Caching is the cheapest lever there is. But a bad cache hit is worse than no cache: it serves a **wrong, stale, or another user's** answer at full confidence.

This lab implements the six cache layers from Shivani Virdi's post (2026-11-26, *"If I had to pull one lever to make an AI system efficient and cheap, I'd go for caching"*) around a small support-answer agent — each layer with its failure mode as a runnable test: **the break AND the guard.** The earlier a cache sits, the more work a hit skips and the more damage a bad hit does — so every key carries tenant, prompt version, model and data/index version where the post says so, and invalidation is treated as a first-class design question.

**Why no agent framework?** Plain Python + LiteLLM on purpose: the subject is cache mechanics *around* an agent loop, and a framework would hide exactly the layers being studied. The agent is still a real agent — separate system prompt (`src/agent_cache_lab/prompts.py`, never inline), a visible `CachedSupportAgent` class, and typed tool definitions (`tools.py`).

## The six layers

| # | Layer | Implementation | Key design | Break | Guard |
|---|---|---|---|---|---|
| 1 | Exact response | Real (`ExactCache`) | hash of input + prompt version + model + output settings + data version + tenant | Stale answer after prompt/model/data changes | Version fields in the key — a bump misses correctly. `NaiveExactCache` (input-only key, unsafe demo) is shown serving the stale answer in a test |
| 2 | Semantic | Real (`SemanticCache`) | Embedding, filtered by tenant + prompt version + model | "cancel my order" ≈ "cancel my subscription" — near-identical wording, different answer. One fixed threshold is not a correctness guarantee | Configurable threshold **plus** an intent-signature check: differing intent words refuse the hit even above threshold |
| 3 | Embedding & retrieval | Real (`EmbeddingCache`, `RetrievalCache`) | Chunk hash + embedding-model version; query + index version + caller's access filters | New embedding model voids every cached embedding; changed documents stale the results | Model-version in the key invalidates all; document change bumps `index_version`; access filter in the key stops cross-tenant result sharing |
| 4 | Tool-result | Real (`ToolResultCache`) | Tool + normalised args + tool version + caller (tenant/user) context, TTL-bounded | Underlying data changes between calls — a hit inside the TTL is a stale read | TTL, tool-version bump, or explicit `invalidate()` forces a fresh call. The lab *shows* the stale read inside the TTL rather than hiding it |
| 5 | Provider prompt cache | **Simulator/analyzer** (`PromptPrefixAnalyzer`) | Provider-side: the processed prompt prefix itself | One changed token invalidates everything after it | Layout is the lever: fixed content first, per-request content last. The analyzer computes shared-prefix length and first-difference position per layout |
| 6 | Engine KV / prefix cache | **Simulator** (`KVPrefixCacheSim`) | Block hash covering the full prefix, per block | Eviction under memory pressure; cross-tenant timing leakage | Per-tenant `cache_salt`: identical prefixes from different tenants do not share blocks (with salt off, they do — shown in a test). LRU eviction under a small block budget drops reuse measurably |

Pipeline order in the agent: **exact → semantic → retrieval/embedding → tool-result → model call.** A savings ledger records hits/misses and estimated work skipped (tokens, embedding calls, tool calls, retrieval searches) per layer; the demo prints it as one table.

## Architecture

```
src/agent_cache_lab/
  prompts.py    system prompt + PROMPT_VERSION (separate, per repo rule)
  agent.py      CachedSupportAgent, stub model, LiteLLM live model
  caches.py     Exact / Naive / Semantic / Embedding / Retrieval / Tool caches + KnowledgeBase
  embeddings.py deterministic offline embedder + LiteLLM embedder, cosine
  tools.py      typed tool definitions + mutable OrderStore (read-only lookup tool)
  prefix.py     layer 5 analyzer    kvsim.py  layer 6 simulator
  ledger.py     SavingsLedger
scripts/demo.py       deterministic offline demo (PASS/FAIL per check)
scripts/live_test.py  real LiteLLM chat + embeddings, asserts on state
tests/                break + guard per layer, pipeline, tenant isolation, ledger
```

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python scripts/demo.py     # deterministic, no keys needed
.venv/bin/python -m pytest -q        # full suite
GEMINI_API_KEY=... .venv/bin/python scripts/live_test.py   # live (see below)
```

## Configuration

| Env | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `gemini/gemini-3.5-flash-lite` | LiteLLM chat model (live path) |
| `EMBEDDING_MODEL` | `gemini/gemini-embedding-001` | LiteLLM embedding model (live path) |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Key for the live test (from env only) |

Semantic threshold, TTL, block size/budget, and `cache_salt` are constructor arguments on the respective classes.

**Live test scenario:** ask a question (miss, model called) → ask it verbatim (exact hit, no model call) → ask a reworded version (semantic hit) → ask the near-miss variant (must NOT be served the cached answer). It asserts on cache stats and model-call count, never on exact wording.

**Live-verified 2026-11-26** (Gemini `gemini-3.5-flash-lite` chat + `gemini-embedding-001` embeddings): all live checks passed — verbatim repeat served from the exact cache, reworded question from the semantic cache, and the "cancel my order" / "cancel my subscription" pair scored **above** the similarity threshold with real embeddings yet was still refused by the intent guard, exactly the failure the source post warns about. 3 model calls across 6 questions.

## Honest limits

- **Layers 5–6 are simulators/analyzers, not a serving engine.** They model prefix reuse, first-difference invalidation, block eviction and salt isolation; they do not talk to a provider cache or a vLLM server.
- **The offline embedder is deterministic and illustrative** — token-overlap hashing. It can show key/filter/threshold mechanics and the intent guard, but semantic behaviour (what is *actually* similar) is only meaningful with real embeddings on the live path.
- **TTL staleness is a real risk the lab exposes rather than solves:** inside the TTL, the tool cache will serve the old value. The demo and tests show that stale read on purpose.
- Single-process, in-memory scope (no Redis/SQLite persistence, no distributed invalidation). That is deliberate: the failure modes are visible in one file, in one run.

Inspired by Shivani Virdi's LinkedIn post on the six places to cache an AI system (2026-11-26).
