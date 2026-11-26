"""agent-cache-lab: six cache layers, each with its break and its guard."""
__version__ = "0.1.0"
from .agent import CachedSupportAgent
from .caches import ExactCache, NaiveExactCache, SemanticCache, EmbeddingCache, RetrievalCache, ToolResultCache, KnowledgeBase
from .prefix import PromptPrefixAnalyzer
from .kvsim import KVPrefixCacheSim
from .ledger import SavingsLedger
__all__ = ["CachedSupportAgent","ExactCache","NaiveExactCache","SemanticCache","EmbeddingCache","RetrievalCache","ToolResultCache","KnowledgeBase","PromptPrefixAnalyzer","KVPrefixCacheSim","SavingsLedger"]
