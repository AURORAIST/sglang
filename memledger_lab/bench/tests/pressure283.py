"""Which observed actions overlap a waiting begin and two confirmed transactions?
Time with n waiters enters the physical ledger once, and the waiting ledger n times.
"""
from collections import Counter,defaultdict
from real273 import Real273
require = Real273.require
save = Real273.save
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from trial280 import Trial280
LABELS = Trial280.LABELS
from real273 import Real273
ROOT = Real273.ROOT
OUT=ROOT/'docs/research/283-admission-order'


class Pressure283:
    Evidence277 = Evidence277
    Real273 = Real273
    Trial280 = Trial280
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    ROOT = ROOT
    defaultdict = defaultdict
    receipts = receipts
    require = require
    save = save

    @staticmethod
    def scan(m,arm,reference,*,tag='e'):
        t=Pressure283.FOLDER/tag/'trial'
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Pressure283.receipts(t,m)
        tx=z['tx'];w=z['window274']
        Pressure283.require(set(cmap.values())==set(tx) and len(cmap)==64,'owner mapping')
        snapshot={x[0]:x for x in z['decisions278']}
        final={h:b for i,a,b,n,slot,rs in w['batch'] for h,k,_,_,_,_,_,_,_,done in rs if k!='C' and done}
        Pressure283.require(set(final)==set(outputs),'missing terminal positions')
        ev=Pressure283.defaultdict(list)
        def span(kind,key,a,b):
            Pressure283.require(a<=b,'reversed span')
            if a<b:ev[a].append((kind,key,1));ev[b].append((kind,key,0))
        for h,x in cmap.items():
            v=tx[x]
            selected=next(e[1] for e in heads[h] if e[0]==choice[h])
            span('pending',x,c['tx'][x]['begin'][0],v['begin'][0])
            span('held',x,v['begin'][1],v['publish'][0])
            span('enqueued',x,v['enqueue'][1],selected)
            span('started',x,selected,v['publish'][0])
        for i,b in enumerate(bs):span('batch',i,b[2],b[5])
        for item in w['search']:ev[item[1]].append(('search',item,1))
        groups=Pressure283.defaultdict(lambda:[0,0]);ar=Pressure283.defaultdict(set);vis=Pressure283.Counter();u0=set()
        first=min(ev)
        for now,items in sorted(ev.items()):
            held=ar['held'];pending=ar['pending']
            Pressure283.require(len(held)<=2 and not held&pending and len(ar['batch'])<=1,'serial bound')
            if len(held)==2 and pending:
                dur=now-first
                stage='started' if ar['started'] else ('enqueued' if ar['enqueued'] else 'staging')
                Pressure283.require((ar['started']|ar['enqueued'])<=held,'owner without transaction')
                idx=next(iter(ar['batch']),None)
                role='between' if idx is None else (''.join(sorted(set(bs[idx][8]))) or 'D')
                Pressure283.require(role in {'D','C','Q','CQ','between'},'unclassified batch')
                groups[stage,role][0]+=dur;groups[stage,role][1]+=dur*len(pending)
            for k,h,add in items:
                if k=='search':continue
                if add:ar[k].add(h)
                else:ar[k].remove(h)
            if len(ar['held'])==2 and ar['pending']:
                for k,item,_ in items:
                    if k!='search':continue
                    n,stamp,allow,live,prefix,hs,pick=item
                    if prefix:continue
                    vis['first_position']+=1
                    Pressure283.require(all(type(x[1]) is int and x[1]==int(x[0] in cmap) for x in hs),'head role')
                    commits=[x[0] for x in hs if x[1]]
                    if not commits:continue
                    Pressure283.require(all(cmap[h] in ar['held'] for h in commits),'candidate with no owner')
                    u0.update(commits)
                    if pick in commits:vis['commit_proposal']+=1
                    elif pick is not None:vis['query_proposal']+=1
                    elif allow:
                        vis['no_pick_decode_allowed']+=1
                        score,decode=snapshot[n][1],snapshot[n][4]
                        Pressure283.require(score['selected']=='decode' and score['choices']==len(hs)+1 and
                                score['best_loss']<=score['worst_loss'] and decode>0,'planner action receipt')
                        if len(hs)==1:
                            vis['only_commit_head']+=1
                            vis['only_commit_higher_loss' if score['worst_loss']>score['best_loss'] else
                                'only_commit_tied_loss']+=1
                        if score['worst_loss']==score['best_loss']:vis['all_loss_tied']+=1
                        fresh=[last+55*Pressure283.M-stamp for uid,last,arr,failed in snapshot[n][2]
                               if final[uid]>stamp and last is not None and not failed and stamp<last+55*Pressure283.M]
                        if fresh:
                            vis['with_unexpired_decode']+=1
                            cheapest=min(x[4] for x in hs if x[1])
                            if cheapest>min(fresh):vis['fee_exceeds_min_slack']+=1
                            available=[s for s in fresh if decode<=s+1]
                            if available:
                                vis['decode_still_fits']+=1
                                if cheapest+decode>min(available)+1:vis['fee_plus_decode_exceeds']+=1
                        else:vis['no_unexpired_decode']+=1
                    else:vis['no_pick_decode_disabled']+=1
            first=now
        Pressure283.require(not any(ar.values()),'open intervals')
        evidence=[dict(arm=arm,stage=s,role=k,wall_ms=round(a/Pressure283.M,6),pending_ms=round(b/Pressure283.M,6))
                  for (s,k),(a,b) in sorted(groups.items())]
        Pressure283.require(u0 and vis['no_pick_decode_allowed']==vis['with_unexpired_decode']+vis['no_unexpired_decode'],
                'pressure coverage')
        row=dict(arm=arm,distinct_commit_heads=len(u0),
                 **{k:vis[k] for k in ('first_position','commit_proposal','query_proposal','no_pick_decode_allowed','no_pick_decode_disabled','with_unexpired_decode','no_unexpired_decode','fee_exceeds_min_slack','decode_still_fits','fee_plus_decode_exceeds',
                    'only_commit_head','only_commit_higher_loss','only_commit_tied_loss','all_loss_tied')})
        for j,clock in enumerate(('wall','pending')):
            total=sum(g[j] for g in groups.values())
            Pressure283.require(abs(total/Pressure283.M-reference['wall_full_ms' if not j else 'full_ms'])<.000001,'full overlap conservation')
            row[clock+'_ms']=round(total/Pressure283.M,6)
            for k in ('C','CQ','D','Q','between'):
                row[clock+'_'+k]=round(sum(v[j] for (_,r),v in groups.items() if r==k)/Pressure283.M,6)
            for k in ('staging','enqueued','started'):
                row[clock+'_'+k]=round(sum(v[j] for (s,_),v in groups.items() if s==k)/Pressure283.M,6)
        return row,evidence



    @staticmethod
    def run(arms,out=OUT,*,tag='e',section='281'):
        items=[];cells=[]
        for m,arm in zip(Pressure283.MODES,Pressure283.LABELS,strict=True):
            ref=next(r for r in arms if r['section']==section and r['arm']==arm)
            row,data=Pressure283.scan(m,arm,ref,tag=tag)
            items.append(row);cells.extend(data)
        if out is not None:Pressure283.save(out/'pressure.csv',items);Pressure283.save(out/'activities.csv',cells)
        return items

