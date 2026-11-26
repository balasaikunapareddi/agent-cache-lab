"""Layer 5 SIMULATOR/ANALYZER: provider prompt cache.
Provider reuses the processed prompt prefix; one changed token invalidates
everything after it. Lever = layout: fixed content first, per-request last.
"""
def _toks(s): return s.split()

class PromptPrefixAnalyzer:
    def __init__(self, stable_parts, per_request_parts_list):
        # stable_parts: list[str]; per_request_parts_list: list[list[str]] one per request
        self.stable=stable_parts; self.requests=per_request_parts_list
    def _assemble(self, layout, i):
        if layout=="stable_first": return " ".join(self.stable + self.requests[i])
        return " ".join(self.requests[i] + self.stable)  # per_request_first
    def shared_prefix_len(self, layout):
        prompts=[_toks(self._assemble(layout,i)) for i in range(len(self.requests))]
        if not prompts: return []
        out=[0]  # first request: no prior prefix to reuse
        for prev, cur in zip(prompts, prompts[1:]):
            n=0
            for a,b in zip(prev,cur):
                if a==b: n+=1
                else: break
            out.append(n)
        return out
    def first_difference(self, layout):
        prompts=[_toks(self._assemble(layout,i)) for i in range(len(self.requests))]
        if len(prompts)<2: return None
        a,b=prompts[0],prompts[1]
        for i,(x,y) in enumerate(zip(a,b)):
            if x!=y: return i
        return min(len(a),len(b))
    def compare(self):
        res={}
        for layout in ("stable_first","per_request_first"):
            shared=self.shared_prefix_len(layout)
            total=sum(len(_toks(self._assemble(layout,i))) for i in range(len(self.requests)))
            res[layout]={"shared_prefix_per_request":shared,
                         "total_reusable_tokens":sum(shared),
                         "total_tokens":total,
                         "benefit_ratio": round(sum(shared)/total,3) if total else 0,
                         "first_difference_position": self.first_difference(layout)}
        return res
