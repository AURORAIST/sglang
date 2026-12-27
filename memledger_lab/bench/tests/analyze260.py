"""Read-only replay audit for 259/260. Writes only aggregate tables and anonymous events."""
from pathlib import Path
from collections import defaultdict,Counter
from math import ceil
from statistics import median,mean
import json,hashlib,sys,csv
from joined257 import fetch,compare
from excess257 import metrics,audit
from analyze258 import query_metrics,measure
from route257 import key
from evidence252 import ROOT
from study260 import MODES
lab=ROOT/'memledger_lab'
def save(p,rows):
    assert rows
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})
def q(v,p=.99):
    return sorted(v)[ceil(len(v)*p)-1]
def rd(p):
    return json.loads(p.read_text())
def by(rr):
    return {(r['session_key'],r['turn']):r for r in rr if r['op']=='query'}
def rate(r):
    return r['first_token_ms']-r['start_ms']<=120 and max(r['gaps_ms'])<=55
def joint(r):
    return r['first_token_ms']-r['start_ms']<=500 and max(r['gaps_ms'])<=350
def stages(p,m,rows,is260):
    c=rd(p/(m+'.client.json'))
    f=rd(p/(m+'.fences.json'))
    assert c['counts']['segments']==164 and c['counts']['final']==164
    assert len(f)==164 and set(f)==set(c['records'])==set(c['release'])
    rr=rd(p/(m+'.retire.json')) if is260 else {}
    assoc={}
    if is260:
        assert set(rr)==set(f)
        lanes=defaultdict(list)
        for r in rows:
            if r['op']=='query':lanes[key(r['session'])].append(r)
        assert lanes.keys()==c['lanes'].keys()
        for lane,z in lanes.items():
            for k,x in zip(c['lanes'][lane],sorted(z,key=lambda r:r['start_ms']),strict=True):
                assert x['output_tokens']==c['records'][k][2]
                assoc[k]=x
        assert set(assoc)==set(f)
    data=[]
    for k,x in f.items():
        t0,t1,n=c['records'][k]
        tq,t2,t3=c['release'][k]
        enq,at,done,checked,spans,out=x['trace']
        p0,p1,count,wa,wb=out
        assert n==count and p0<=p1<=x['a']<=enq<=at<=done<=checked<=x['b']<=t1<=tq<=t2<=t3
        assert t0<t1 and wb>=wa
        z=dict(arm=m,last=(t1-t0)/1e6,sender=(p1-p0)/1e6,first_queue=(at-enq)/1e6,
                finish=(x['b']-x['a'])/1e6,stream_close=(tq-t1)/1e6,after_stream=(t2-tq)/1e6,
                release=(t3-t2)/1e6,post=(t3-t1)/1e6,end_pair=(t3-t0)/1e6,joined=int(x['used']))
        if is260:
            a,b,rpcs,cleared=rr[k]
            assert cleared and len(rpcs)==1
            u,v,tr=rpcs[0]
            e,h,j,history,hit,window=tr
            assert t2<=a<=u<=e<=h<=j<=v<=b<=t3
            overlaps=Counter()
            for left,right,op,bs in history:
                assert left<=right
                overlaps[op]+=max(0,min(h,right)-max(left,e))
            assert sum(overlaps.values())<=h-e
            assert t3-t1==(tq-t1)+(t2-tq)+(a-t2)+(e-a)+(h-e)+(j-h)+(b-j)+(t3-b)
            r=assoc[k]
            assert abs(z['last']-r['gaps_ms'][-1])<2.0
            extra=(t3-t1)/1e6
            residual=r['end_ms']-r['first_token_ms']-sum(r['gaps_ms'])-extra
            assert abs(residual)<4, residual
            z.update(lane=key(r['session_key']+'#'+str(r['turn']))[:12],tenant=r['tenant'],turn=r['turn'],
                     ttft=r['first_token_ms']-r['start_ms'],maxgap=max(r['gaps_ms']),duration=r['duration_ms'],
                     mid=sum(r['gaps_ms'][:-1]),inbound=(a-t2)/1e6,prequeue=(e-a)/1e6,
                     queue=(h-e)/1e6,work=(j-h)/1e6,reply=(b-j)/1e6,http=(t3-b)/1e6,
                     extend=sum(o for op,o in overlaps.items() if 'EXTEND' in op or 'MIXED' in op)/1e6,
                     decode=overlaps['DECODE']/1e6,overlap=sum(overlaps.values())/1e6,
                     hit=int(hit),op_tail=residual,window=int(window is not None),window_age=(h-window[0])/1e6 if window else None)
        data.append(z)
    return data

def breakdown(label,data):
    out=[]
    for group,part in [('all',data),('release80',[r for r in data if r['release']>80]),
                      ('last120',[r for r in data if r['last']>120]),('firstqueue80',[r for r in data if r['first_queue']>80])]:
        for k in ('last','sender','first_queue','finish','stream_close','after_stream','release','post','end_pair',
                  'inbound','prequeue','queue','work','reply','http','extend','decode','overlap','op_tail'):
            if k not in data[0] or not part:continue
            v=[z[k] for z in part]
            out.append(dict(arm=label,scope=group,field=k,n=len(v),sum_ms=sum(v),p50_ms=median(v),
                            p95_ms=q(v,.95),p99_ms=q(v),max_ms=max(v)))
    return out

def cohort(arms,names,stages):
    res=[];trans=[]
    qrows={m:by(arms[m]) for m in names};keys=set(qrows[names[0]])
    linked={m:{z['lane']:z for z in stages[m]} for m in names if 'lane' in stages[m][0]}
    for subset,fields in [('all',[]),('same_input_length',['prompt_sha256','output_tokens']),('exact',['prompt_sha256','output_sha256'])]:
        ids=sorted(i for i in keys if all(len({qrows[m][i][col] for m in names})==1 for col in fields))
        for m in names:
            xs=[qrows[m][i] for i in ids]
            if not xs:continue
            rel=[linked[m][key(i[0]+'#'+str(i[1]))[:12]]['release'] for i in ids] if linked else []
            res.append(dict(pair='/'.join(names),scope=subset,arm=m,n=len(xs),duration_p99=q([r['duration_ms'] for r in xs]),
               ttft_p99=q([r['first_token_ms']-r['start_ms'] for r in xs]),gap_p99=q([max(r['gaps_ms']) for r in xs]),
               last120=sum(r['gaps_ms'][-1]>120 for r in xs),joint120=sum(map(rate,xs)),joint500=sum(map(joint,xs)),
               release_p99=q(rel) if rel else None,release_gt80=sum(t>80 for t in rel) if rel else None))
        if len(names)!=2:continue
        a,b=names
        for name,fun in [('joint120',rate),('joint500',joint),('last120',lambda r:r['gaps_ms'][-1]<=120),
                         ('duration',lambda r:r['duration_ms']),('maxgap',lambda r:max(r['gaps_ms'])),
                         ('ttft',lambda r:r['first_token_ms']-r['start_ms'])]:
            if name in ('joint120','joint500','last120'):
                pairs=[(fun(qrows[a][i]),fun(qrows[b][i])) for i in ids]
                trans.append(dict(pair=a+'/'+b,scope=subset,n=len(ids),metric=name,recovered=sum(not x and y for x,y in pairs),
                           regressed=sum(x and not y for x,y in pairs),both_bad=sum(not x and not y for x,y in pairs),both_good=sum(x and y for x,y in pairs)))
    return res,trans

def main(section):
    is260=section=='260'
    p=lab/'results'/('release260/paired/trial' if is260 else 'target259/trial')
    names=MODES if is260 else ('natural_poll','natural_target')
    out=ROOT/'docs/research'/('260-lease-fence' if is260 else '259-target-confirmation')
    out.mkdir(parents=True,exist_ok=True)
    arms={m:fetch(p/m) for m in names if (p/(m+'.warnings')).exists()}
    assert arms
    ms=[];st=[];detailed=[];part=[];co=[];trans=[];changes=[];tenants=[];byarm={};tracebins=[]
    for m,xs in arms.items():
        z=stages(p,m,xs,is260);byarm[m]=z
        qq=list(by(xs).values())
        assert len(qq)==164 and len({r['tenant'] for r in qq})==40
        st.extend(measure(p,m,xs))
        detailed.extend(z);part.extend(breakdown(m,z))
        stat=metrics(xs,m)
        wall=max(r['end_ms'] for r in xs)/1000
        u=query_metrics(xs,m)
        midbad=sum(max(r['gaps_ms'][:-1],default=0)>55 for r in qq)
        v=dict(**u,commit_p99=stat['commit_p99'],wall_s=wall,goodput120=u['joint120']/wall,goodput500=u['joint500']/wall,
                terminal_only55=sum(max(r['gaps_ms'][:-1],default=0)<=55<r['gaps_ms'][-1] for r in qq),
                mid_bad55=midbad,mid_violators120=sum(max(r['gaps_ms'][:-1],default=0)>120 for r in qq),
                gt350=sum(max(r['gaps_ms'])>350 for r in qq),
                release_p50=median([r['release'] for r in z]),release_p99=q([r['release'] for r in z]),
                release_sum=sum(r['release'] for r in z),release_gt80=sum(r['release']>80 for r in z),
                close_to_release_p99=q([r['post'] for r in z]),pair_p99=q([r['end_pair'] for r in z]),
                q_wait_gt80=sum(r['first_queue']>80 for r in z),guard_hits=sum(r.get('hit',0) for r in z),
                windows=sum(r.get('window',0) for r in z),input_tok=sum(r['input_tokens'] for r in qq),
                output_tok=sum(r['output_tokens'] for r in qq),joined=sum(r['joined'] for r in z))
        ms.append(v)
        print(section,m,'n',len(z),'release',round(v['release_p99'],3),v['release_gt80'],'hit',v['guard_hits'],'joint',u['joint120'],u['joint500'])
        for t in sorted({r['tenant'] for r in qq}):
            sub=[r for r in qq if r['tenant']==t]
            g=[g for r in sub for g in r['gaps_ms']]
            tenants.append(dict(arm=m,tenant=t,n=len(sub),joint120=sum(map(rate,sub)),joint500=sum(map(joint,sub)),
                         mean_ttft=mean(r['first_token_ms']-r['start_ms'] for r in sub),mean_gap=mean(g),
                         mean_excess55=mean(max(0,g-55) for g in g),p95_maxgap=q([max(r['gaps_ms']) for r in sub],.95)))
        for cut in (55,120,350):
            tracebins.append(audit(xs,m,cut))
    groups=[(names[0],names[1]),(names[3],names[2]),names] if is260 else [names]
    for pair in groups:
        if not set(pair)<=arms.keys():continue
        for m in pair[1:]:
            if len(pair)==2:changes.append(compare(arms[pair[0]],arms[m],pair[0]+'/'+m))
            else:compare(arms[pair[0]],arms[m],pair[0]+'/'+m)
        x,y=cohort(arms,pair,byarm);co+=x;trans+=y
    for k,v in dict(metrics=ms,fences=st,stages=part,requests=detailed,paired=co,transitions=trans,content=changes,tenants=tenants,exposure=tracebins).items():
        if v:save(out/(k+'.csv'),v)
    print('complete',len(arms),len(names))
if __name__=='__main__':
    for s in sys.argv[1:] or ['259','260']:main(s)
