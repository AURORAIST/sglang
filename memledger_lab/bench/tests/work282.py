"""Two clocks for one slot. Account each real batch once and preserve receipt lifetime.
All input is native TP1 execution, not synthetic load or a counterfactual.
"""
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from real273 import Real273
ROOT = Real273.ROOT
rd = Real273.rd
save = Real273.save
require = Real273.require
quant = Real273.quant
halves = Real273.halves
lag_ledger = Real273.lag_ledger
ttft = Real273.ttft
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from window278 import Window278
link = Window278.link
from ledger265 import Ledger265
key = Ledger265.key
group = Ledger265.group
from trial280 import Trial280
LABELS = Trial280.LABELS
OUT=ROOT/'docs/research/282-shared-action'


class Work282:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    ROOT = ROOT
    bisect_left = bisect_left
    bisect_right = bisect_right
    defaultdict = defaultdict
    group = group
    halves = halves
    key = key
    lag_ledger = lag_ledger
    link = link
    quant = quant
    rd = rd
    receipts = receipts
    require = require
    save = save
    ttft = ttft

    @staticmethod
    def scan(tag,m):
        t=Work282.FOLDER/tag/'trial';label=Work282.LABELS[Work282.MODES.index(m)]
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Work282.receipts(t,m)
        w=z['window274'];lookup={x[0]:x for x in w['search']};extra={x[0]:x for x in z['decisions278']}
        linked=Work282.link(rows,c,fs)
        # A physical interval is owned by the system, membership is not a second cost.
        totals=Work282.Counter();wall=Work282.Counter();member=Work282.Counter();seen=set()
        for i,b in enumerate(bs):
            kind=''.join(sorted(set(b[8]))) or 'D'
            work=b[5]-b[2];wait=b[2]-(bs[i-1][5] if i else b[0])
            Work282.require(work>0 and wait>=0,'non-serial TP1')
            totals[kind]+=1;wall[kind]+=work;wall['dispatch']+=wait;member[kind]+=work*b[7]
            if b[8]:seen.add(i)
        Work282.require(sum(wall.values())==bs[-1][5]-bs[0][0],'shared wall clock')
        Work282.require(seen==set(pr),'unknown extensions')
        # Investigate the actual merged write, including the preceding version and publication.
        commits_by_lane=Work282.group([r for r in rows if r['op']=='commit'],lambda r:key(r['session']))
        actual=Work282.defaultdict(list)
        for h,tx in cmap.items():actual[z['tx'][tx]['lane']].append((z['tx'][tx]['begin'][0],h,tx))
        Work282.require(set(actual)==set(commits_by_lane),'lane map')
        table=[];depend=Work282.Counter();armstats=Work282.Counter()
        for lane,arr in actual.items():
            for idx,((_,h,tx),event) in enumerate(zip(sorted(arr),sorted(commits_by_lane[lane],key=lambda e:e['start_ms']),strict=True)):
                Work282.require(event['published_version']==idx+1,'published epoch')
                tr=z['tx'][tx];first=pieces[h][0][0];last=pieces[h][-1][0]
                seq,now,arrival,fee,live,selected,ok,due=next(v for v in heads[h] if v[0]==choice[h])
                dep=next(v[-1] for v in extra[seq][3] if v[0]==h)
                Work282.require(ok and lookup[seq][-1]==h and due is not None if dep else ok and due is None,'dependent query mapping')
                depend['explicit_dependency']+=int(dep)
                # enqueue() covers the native queue hand-off. It is not a C tile completion.
                pub=tr['publish'][1]
                Work282.require(tr['enqueue'][0]<=now<=bs[first][2] and bs[last][4]<=pub<=tr['settle'][1],
                        'commit result or publication timestamp')
                ix={v[0] for v in pieces[h]};activity=Work282.Counter()
                spans=[]
                for j in range(first,last+1):
                    prior=bs[j-1][5] if j>first else now
                    end=min(pub,bs[j][5])
                    activity['between']+=bs[j][2]-prior
                    k='co_batch' if j in ix and len(bs[j][8])>1 else 'own_batch' if j in ix else ('other_extend' if bs[j][8] else 'decode')
                    activity[k]+=end-bs[j][2]
                if pub>bs[last][5]:activity['publish_tail']+=pub-bs[last][5]
                Work282.require(sum(activity.values())==pub-now and min(activity.values())>=0,'transaction span gap')
                first_entry=bs[first][4]-now
                first_action=bs[first][5]-now
                Work282.require(0<first_entry<=first_action,'first step')
                count=sum(k for _,k,_ in pieces[h])
                Work282.require(count==tr['tokens'] and all(lim==128 for _,_,lim in pieces[h]),'tile or carried prefix')
                armstats['continued']+=len(ix)>1
                armstats['fee_below_publish']+=fee<pub-now
                armstats['fee_below_first']+=fee<first_entry
                if len(ix)>1:armstats['continued_fee_below_publish']+=fee<pub-now
                depend['with_live']+=int(live>0)
                table.append(dict(run=tag,arm=label,pieces=len(ix),tokens=count,has_known_dependent=dep,
                        first_roles=bs[first][8],final_roles=bs[last][8],wait_before_choice=round((now-arrival)/Work282.M,4),
                        fee=round(fee/Work282.M,4),first_result=round(first_entry/Work282.M,4),first_action=round(first_action/Work282.M,4),
                        published=round((pub-now)/Work282.M,4),client_publish=round((c['tx'][tx]['publish'][1]-c['tx'][tx]['publish'][0])/Work282.M,4),
                        **{k:round(activity[k]/Work282.M,4) for k in ('own_batch','co_batch','other_extend','decode','between','publish_tail')}))
        Work282.require(len(table)==64,'commit support')
        qs=Work282.lag_ledger(rows)
        bycommit=[q for q in qs if q['before']=='commit']
        overlap=[q for q in bycommit if q['same_session']>0]
        need=Work282.Counter()
        for seq,when,allow,live,selected,hs,pick in w['search']:
            x=extra[seq][3]
            for h,protected,behind,forecast,dep in x:
                if h in cmap:need['commit_options']+=1;need['with_dependency']+=int(dep)
        shared=dict(run=tag,arm=label,batches=len(bs),physical_ms=round(sum(wall[k] for k in totals)/Work282.M,4),
            extension_ms=round(sum(wall[k] for k in totals if k!='D')/Work282.M,4),
            multicharge_extension_ms=round(sum(member[k] for k in totals if k!='D')/Work282.M,4),
            decode_ms=round(wall['D']/Work282.M,4),dispatch_and_idle_ms=round(wall['dispatch']/Work282.M,4),
            total_ms=round(sum(wall.values())/Work282.M,4),
            count_c=len(table),continued=armstats['continued'],explicit_dependents=depend['explicit_dependency'],
            options=need['commit_options'],options_with_known_dependent=need['with_dependency'],after_commit=len(bycommit),
            after_commit_due_while_blocked=len(overlap),blocked_over_120=sum(q['same_session']>120 for q in overlap),
            planned_lost_after_commit=sum(q['passed'] and not q['planned_pass'] for q in overlap),
            continued_fee_below_publish=armstats['continued_fee_below_publish'])
        for k in ('fee','first_result','first_action','published','client_publish','wait_before_choice','own_batch','co_batch','decode','other_extend','between'):
            vals=[x[k] for x in table];shared[k+'_p50']=Work282.quant(vals,.5);shared[k+'_p99']=Work282.quant(vals)
        return shared,table



    @staticmethod
    def run(tags=('c','e'),out=OUT):
        summary=[];rows=[]
        for tag in tags:
            for m in Work282.MODES:
                view,items=Work282.scan(tag,m);summary.append(view);rows.extend(items)
        if out:
            Work282.save(out/'action_costs.csv',summary);Work282.save(out/'commits.csv',rows)
        return summary


if __name__=='__main__':
    for x in Work282.run():
        print(x['run'],x['arm'],x['fee_p50'],x['first_result_p50'],x['published_p50'],x['options_with_known_dependent'])
