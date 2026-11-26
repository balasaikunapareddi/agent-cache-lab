"""Deterministic offline embedder + real LiteLLM embedder.

Offline: token-hashing bag-of-words, L2-normalised. Cosine therefore tracks
token overlap. It is illustrative only — see README honest limits.
"""
import hashlib, math, re

DIM = 256
def _tokens(text): return re.findall(r"[a-z0-9]+", text.lower())

class DeterministicEmbedder:
    model_version = "offline-hash-v1"
    def embed(self, text: str) -> list[float]:
        v=[0.0]*DIM
        for tok in _tokens(text):
            h=int(hashlib.sha256(tok.encode()).hexdigest()[:8],16)
            v[h % DIM] += 1.0
        n=math.sqrt(sum(x*x for x in v)) or 1.0
        return [x/n for x in v]
    def __call__(self, text): return self.embed(text)

def cosine(a,b): return sum(x*y for x,y in zip(a,b))

class LiteLLMEmbedder:
    def __init__(self, model="gemini/gemini-embedding-001"):
        self.model=model; self.model_version=model
    def embed(self, text):
        import litellm
        r=litellm.embedding(model=self.model, input=[text])
        return list(r.data[0]["embedding"])
    __call__=embed
