from dataclasses import dataclass, field

@dataclass
class LayerStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    work_skipped: int = 0  # tokens / embedding calls / tool calls, per layer meaning
    unit: str = "tokens"
    @property
    def hit_rate(self): return (self.hits/self.lookups) if self.lookups else 0.0

class SavingsLedger:
    def __init__(self):
        self.layers: dict[str, LayerStats] = {}
    def _get(self, layer, unit="tokens"):
        return self.layers.setdefault(layer, LayerStats(unit=unit))
    def record(self, layer, hit: bool, work_skipped: int = 0, unit="tokens"):
        s=self._get(layer,unit); s.lookups+=1
        if hit: s.hits+=1; s.work_skipped+=work_skipped
        else: s.misses+=1
    def summary(self):
        return {k: {"lookups":v.lookups,"hits":v.hits,"misses":v.misses,
                    "hit_rate":round(v.hit_rate,3),"work_skipped":v.work_skipped,"unit":v.unit}
                for k,v in self.layers.items()}
    def render_table(self):
        lines=["| Layer | Lookups | Hits | Hit rate | Est. work skipped |",
               "|---|---|---|---|---|"]
        for k,v in self.layers.items():
            lines.append(f"| {k} | {v.lookups} | {v.hits} | {v.hit_rate:.0%} | {v.work_skipped} {v.unit} |")
        return "\n".join(lines)
