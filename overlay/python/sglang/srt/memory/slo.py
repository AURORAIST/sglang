"""SLO contracts, independent of torch, server configuration and scheduling."""
from math import isfinite



class Slo:
    @staticmethod
    def ttft_budget_ms(tokens, base_ms=120., profile="fixed"):
        """Budget at admission, never inflated after a queueing delay or a miss."""
        if profile not in ("fixed", "length"):
            raise ValueError("SLO profile must be fixed or length")
        if not isfinite(base_ms) or base_ms <= 0:
            raise ValueError("TTFT must be finite and positive")
        if profile == "fixed":
            return base_ms
        if type(tokens) is not int or tokens < 0:
            raise ValueError("length profile requires a nonnegative input length")
        # Total submitted context. No forecast of output length or cache misses.
        return base_ms * (1 if tokens <= 64 else 1.5 if tokens <= 512
                          else 2 if tokens <= 2048 else 3)

ttft_budget_ms = Slo.ttft_budget_ms

