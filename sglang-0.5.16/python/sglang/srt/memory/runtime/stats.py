from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, Any, Optional
import sys
import os

# Ensure packages directory is in path for memt_ledger
_packages_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../../packages/memt-ledger/src"))
if os.path.exists(_packages_path) and _packages_path not in sys.path:
    sys.path.append(_packages_path)

try:
    from memt_ledger.ledger import Ledger
    from memt_ledger.stores import JsonlStore
except ImportError:
    Ledger = None
    JsonlStore = None

@dataclass
class MemoryStats:
    queries: int = 0
    commits: int = 0
    tokens_read: int = 0
    tokens_written: int = 0
    kv_hits: int = 0
    kv_misses: int = 0
    transactions_begun: int = 0
    transactions_published: int = 0
    transactions_aborted: int = 0

class MemoryStatsRegistry:
    def __init__(self):
        self.session_stats: Dict[str, MemoryStats] = defaultdict(MemoryStats)
        self.ledger: Optional[Ledger] = None
        self._init_ledger()

    def _init_ledger(self):
        if Ledger is not None:
            log_path = os.environ.get("MEMT_LEDGER_PATH")
            store = JsonlStore(log_path) if log_path else None
            self.ledger = Ledger(store=store)

    def record_query(self, session_id: str, tokens_read: int = 0, tenant_id: str = "default"):
        stats = self.session_stats[session_id]
        stats.queries += 1
        stats.tokens_read += tokens_read
        if self.ledger:
            self.ledger.read(tenant_id, session_id, "kv", units=float(tokens_read or 1))

    def record_commit(self, session_id: str, tokens_written: int = 0, tenant_id: str = "default"):
        stats = self.session_stats[session_id]
        stats.commits += 1
        stats.tokens_written += tokens_written
        if self.ledger:
            self.ledger.write(tenant_id, session_id, "kv", units=float(tokens_written or 1))

    def record_transaction(self, session_id: str, action: str, tenant_id: str = "default"):
        stats = self.session_stats[session_id]
        if action == "begin":
            stats.transactions_begun += 1
        elif action == "publish":
            stats.transactions_published += 1
            if self.ledger:
                # Promotion to a more permanent state (e.g. matrix memory)
                self.ledger.record("promote", tenant_id, session_id, "matrix", units=1.0)
        elif action == "abort":
            stats.transactions_aborted += 1

    def record_kv_event(self, session_id: str, hit: bool, tenant_id: str = "default"):
        stats = self.session_stats[session_id]
        if hit:
            stats.kv_hits += 1
        else:
            stats.kv_misses += 1

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        base_stats = {k: {
            "queries": v.queries,
            "commits": v.commits,
            "tokens_read": v.tokens_read,
            "tokens_written": v.tokens_written,
            "kv_hits": v.kv_hits,
            "kv_misses": v.kv_misses,
            "transactions_begun": v.transactions_begun,
            "transactions_published": v.transactions_published,
            "transactions_aborted": v.transactions_aborted,
        } for k, v in self.session_stats.items()}
        
        if self.ledger:
            for session_id, stats in base_stats.items():
                try:
                    # Provide simple economic insight if ledger is available
                    metrics = self.ledger.tax_load("default", session_id, "matrix")
                    stats["economic"] = {
                        "rho": metrics["rho"],
                        "n_eff": metrics["n_eff"],
                        "n_eff_star": metrics["n_eff_star"],
                        "is_profitable": metrics["rho"] < 1.0 if metrics["rho"] != 0 else False
                    }
                except Exception:
                    pass
        return base_stats

# Global registry instance for the tokenizer process
registry = MemoryStatsRegistry()
