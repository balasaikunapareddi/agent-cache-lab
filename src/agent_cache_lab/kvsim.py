"""Layer 6 SIMULATOR: engine KV / prefix cache (vLLM-style).
Block-based prefix reuse: each block's hash covers the full prefix up to it.
LRU eviction under a small block budget; per-tenant cache_salt isolates tenants.
"""
import hashlib
from collections import OrderedDict

def _h(s): return hashlib.sha256(s.encode()).hexdigest()[:16]

class KVPrefixCacheSim:
    def __init__(self, block_size=4, max_blocks=8, use_salt=True):
        self.block_size=block_size; self.max_blocks=max_blocks; self.use_salt=use_salt
        self.cache=OrderedDict()  # block_hash -> True
        self.hits=0; self.misses=0; self.evictions=0
    def _blocks(self, tokens, tenant):
        salt=tenant if self.use_salt else ""
        out=[]; prefix=""
        for i in range(0, len(tokens), self.block_size):
            chunk=tuple(tokens[i:i+self.block_size])
            prefix += " ".join(chunk)+"|"
            out.append(_h(salt+"::"+prefix))
        return out
    def process(self, tenant, text):
        tokens=text.split(); hits=misses=0
        for bh in self._blocks(tokens, tenant):
            if bh in self.cache:
                self.cache.move_to_end(bh); hits+=1; self.hits+=1
            else:
                misses+=1; self.misses+=1
                self.cache[bh]=True
                if len(self.cache)>self.max_blocks:
                    self.cache.popitem(last=False); self.evictions+=1
        return {"hits":hits,"misses":misses}
    @property
    def hit_rate(self):
        t=self.hits+self.misses; return self.hits/t if t else 0.0
