"""Join every commit to its first dependent query. Screen for a move upstream of the timed queue."""
from split267 import Split267
K = Split267.K
PHASES = Split267.PHASES
analyze = Split267.analyze
attach_rows = Split267.attach_rows
intersect = Split267.intersect
occupancy = Split267.occupancy
partition = Split267.partition
q = Split267.q
from guard266 import Guard266
direction = Guard266.direction
class Effect267:
    Guard266 = Guard266
    K = K
    PHASES = PHASES
    Split267 = Split267
    analyze = analyze
    attach_rows = attach_rows
    intersect = intersect
    occupancy = occupancy
    partition = partition
    q = q
    direction = direction

    @staticmethod
    def maps(rows):
        sub={x['arm']:{} for x in rows}
        for r in rows:
            assert r['id'] not in sub[r['arm']]
            sub[r['arm']][r['id']]=r
        assert all(set(sub[a])==set(sub['A1']) for a in ARMS)
        return sub

    @staticmethod
    def screen(dt):
        if dt['pre_run']<0 and dt['intent_to_first']>0:return 'moved_before_slot'
        if dt['intent_to_first']<0 and dt['planned']>0:return 'later_completion'
        if dt['planned']<0 and dt.get('next_plan',0)>0:return 'later_successor'
        if max(dt.values())>0:return 'mixed'
        return 'no_increase'

    @staticmethod
    def report(tag):
        d,o=loc(tag);src=Effect267.maps(tab(o,'admission_'+tag+'_intents'))
        follow={a:{} for a in ARMS}
        for u in tab(o,'chains'):
            if u['op']=='q' and u['previous_op']=='c':
                assert u['previous'] not in follow[u['arm']]
                follow[u['arm']][u['previous']]=u
        options=['gate','full','retry_gap_open','to_admit','pre_run','intent_to_first','queue','held','own','planned','next_prior','next_plan']
        for a in ARMS:
            assert set(follow[a])==set(follow['A1'])
            for k,u in src[a].items():
                nex=follow[a].get(k)
                if nex:
                    assert nex['tenant']==u['tenant']
                    u.update(next_prior=nex['prior'],next_plan=nex['planned'])
        joined=[];checks=[];ranges=[]
        for k in sorted(src['A1']):
            vals={x:[float(src[a][k][x]) for a in ('A1','A2','B1','B2')] for x in options if x in src['A1'][k]}
            now=src['A1'][k]
            ranges.append(dict(id=k,tenant=now['tenant'],turn=now['turn'],tokens=now['tokens'],
                    **{m:Effect267.direction(z[:2],z[2:]) if (z:=vals.get(m)) else 'na' for m in options}))
        for pair,i,j in PAIRS:
            for k in sorted(src[i]):
                x,y=src[i][k],src[j][k]
                assert (x['tenant'],x['tokens'],x['turn'])==(y['tenant'],y['tokens'],y['turn'])
                delta={m:float(y[m])-float(x[m]) for m in options if m in x}
                assert abs(delta['intent_to_first']-delta['pre_run']-delta['to_admit']-float(y['alloc'])+float(x['alloc']))<.0001
                joined.append(dict(pair=pair,id=k,tenant=x['tenant'],turn=x['turn'],tokens=x['tokens'],a_429=x['retries'],b_429=y['retries'],
                    blocked=y['blocked'],policy=y['policy'],reasons=y['reasons'],verdict=Effect267.screen(delta),
                    **{'d_'+m:delta.get(m) for m in options}))
            for subset in ('all','delayed','not_delayed'):
                rows=[r for r in joined if r['pair']==pair and (subset=='all' or (r['blocked']=='1')==(subset=='delayed'))]
                summary=Counter(r['verdict'] for r in rows)
                print(pair,subset,len(rows),dict(summary))
                for m in options:
                    changes=[r['d_'+m] for r in rows if r['d_'+m] is not None]
                    if not changes:continue
                    checks.append(dict(pair=pair,subset=subset,field=m,n=len(changes),sum_delta=sum(changes),median_delta=median(changes),
                            min_delta=min(changes),max_delta=max(changes),worse=sum(t>0 for t in changes),better=sum(t<0 for t in changes)))
            print('affected',pair,[(r['tenant'],r['turn'],r['verdict'],*[round(r['d_'+k]) for k in ['gate','pre_run','intent_to_first','planned']])
                     for r in joined if r['pair']==pair and (int(r['blocked']) or int(r['a_429']) or int(r['b_429']))])
        for f in ('pre_run','intent_to_first','held','own','planned','next_prior','next_plan'):
            print(f,Counter(v[f] for v in ranges))
        save(o/'impact.csv',joined);save(o/'impact_summary.csv',checks);save(o/'impact_ranges.csv',ranges)

if __name__=='__main__':Effect267.report('267')
