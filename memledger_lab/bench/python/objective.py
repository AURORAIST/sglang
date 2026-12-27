"""Shared live-query SLA. A collapsed stream cannot prove a maximum gap."""
import math
from pathlib import Path
import runpy

# Single contract source. Loading the dependency-free file avoids importing torch.
ttft_budget_ms = runpy.run_path(str(Path(__file__).resolve().parents[3] /
    "overlay/python/sglang/srt/memory/slo.py"))["ttft_budget_ms"]


def threshold(row, base=120., profile="fixed"):
    tokens = row.get("input_tokens")
    if profile=="length" and (type(tokens) is not int or tokens < 0):
        return None  # incomplete measurements cannot earn a relaxed deadline
    return ttft_budget_ms(tokens, base, profile)


def resolve_contract(args, before):
    data = before.get("/memt/vdq") or {}
    cfg = data.get("service_plan", {}) if isinstance(data, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}
    profile = getattr(args, "slo_profile", None) or cfg.get("slo_profile", "fixed")
    base = getattr(args, "slo_ttft_ms", None)
    if base is None:
        base = cfg.get("ttft_base_ms", 120.)
    gap = getattr(args, "slo_gap_ms", None)
    if gap is None:
        gap = (cfg.get("gap_ms") if cfg.get("slo_profile")==profile else None)
        if gap is None:
            gap = 120. if profile=="length" else 55.
    ttft_budget_ms(1, base, profile)
    if not math.isfinite(gap) or gap<=0:
        raise ValueError("gap must be finite and positive")
    args.slo_profile, args.slo_ttft_ms, args.slo_gap_ms = profile, base, gap
    return dict(source="server" if "slo_profile" in cfg else "legacy_or_explicit",
                server_profile=cfg.get("slo_profile"), server_gap_ms=cfg.get("gap_ms"),
                server_base_ms=cfg.get("ttft_base_ms"), evaluation_profile=profile,
                evaluation_base_ms=base, evaluation_gap_ms=gap,
                mismatch=bool("slo_profile" in cfg and
                    (cfg["slo_profile"],cfg.get("ttft_base_ms"),cfg.get("gap_ms"))!=(profile,base,gap)))


def ttft(row):
    a,b = row.get("start_ms"),row.get("first_token_ms")
    if a is not None and b is not None:
        return b-a
    t = row.get("ttft_ms")
    return None if t is None else t+(row.get("admission_wait_ms") or 0)

def halves(row, first_ms=120., gap_ms=55., profile="fixed"):
    first_ms=threshold(row,first_ms,profile)
    t=ttft(row)
    ok=bool(row.get("ok")) and t is not None and math.isfinite(t) and t>=0
    gaps=row.get("gaps_ms") or ()
    n=row.get("output_tokens")
    measured=(not row.get("coalesced") and (n is None or (n>=1 and len(gaps)==n-1))
              and all(math.isfinite(g) and 0<=g<=gap_ms for g in gaps))
    return ok and first_ms is not None and t<=first_ms, ok and measured

def good(row, first_ms=120., gap_ms=55., profile="fixed"):
    return all(halves(row,first_ms,gap_ms,profile))
