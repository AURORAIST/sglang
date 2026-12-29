"""Diagnostic lower bound. Never forecasts an allocator receipt or controls policy."""
from math import isfinite



class ReleaseBound:
    @staticmethod
    def first_token_floor(*, observed, released, service, free, need, remaining,
                          step, nonpreemptive, synchronous):
        """Seconds from release. Return None for an unknown or unsupported model.

        remaining: positive known minimum rounds for each pinned, unit-size slot.
        step: lower bound on one shared round, including decision overhead.
        service: lower bound after the capacity gate. Free excludes evictable
        idle slots only if they cannot become available before a round completes.
        """
        if nonpreemptive is not True or synchronous is not True:
            return None
        if any(type(x) not in (int,float) or not isfinite(x) or x < 0
               for x in (observed,released,step,service)) or observed < released:
            return None
        if type(need) is not int or type(free) is not int or need < 0 or free < 0:
            return None
        k = max(0, need-free)
        cost = observed-released+service
        if not k:
            return cost
        if not isinstance(remaining,(list,tuple)) or len(remaining)<k:
            return None
        if any(type(x) is not int or x < 1 for x in remaining):
            return None
        # One shared decode round advances all streams, so use an order statistic.
        return cost + sorted(remaining)[k-1]*step

first_token_floor = ReleaseBound.first_token_floor

