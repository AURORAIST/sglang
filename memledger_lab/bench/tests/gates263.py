"""Non-compensatory comparisons. No new latency targets or weights."""
lower=('first_p99','maxgap_p99','last_p99','duration_p99','commit_p99','commit_p95','mid55','mid120','last_gt120','planned_first_p99','per_tenant_worst55','sum_gap_excess55')
higher=('joint120','goodput120','per_tenant_min120','joint500')
def gates(a,b):
    for col in lower+higher:
        yield dict(metric=col,baseline=a[col],candidate=b[col],delta=b[col]-a[col],
                   better='lower' if col in lower else 'higher',passed=int(b[col]<=a[col] if col in lower else b[col]>=a[col]))
def transitions(a,b,keys,fn):
    return dict(n=len(keys),old=sum(fn(a[k]) for k in keys),new=sum(fn(b[k]) for k in keys),
              recovered=sum(not fn(a[k]) and fn(b[k]) for k in keys),
              regressed=sum(fn(a[k]) and not fn(b[k]) for k in keys))
