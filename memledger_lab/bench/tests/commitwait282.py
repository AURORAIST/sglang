"""Account client-visible Commit duration, two-admission overlap and order changes from receipts."""
from collections import Counter,defaultdict
from real273 import Real273
require = Real273.require
rd = Real273.rd
save = Real273.save
quant = Real273.quant
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from ledger265 import Ledger265
key = Ledger265.key
group = Ledger265.group
from work282 import Work282
OUT = Work282.OUT
from trial280 import Trial280
LABELS = Trial280.LABELS


class Commitwait282:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Trial280 = Trial280
    Work282 = Work282
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    defaultdict = defaultdict
    group = group
    key = key
    quant = quant
    rd = rd
    receipts = receipts
    require = require
    save = save

    @staticmethod
    def occupancy(lo,hi,peers):
        # Conservative busy window: successful worker.begin return to worker.publish entry.
        # This measures coexisting open transactions only, not physical GPU occupancy.
        bounds=sorted({lo,hi}|{p for a,b in peers for p in (a,b) if lo<p<hi})
        bins=Commitwait282.Counter()
        for x,y in zip(bounds,bounds[1:]):
            busy=sum(a<=x and y<=b for a,b in peers)
            Commitwait282.require(0<=busy<=2,'transaction cap drift')
            bins[busy]+=y-x
        Commitwait282.require(sum(bins.values())==hi-lo,'begin waiting-time partition')
        return bins



    @staticmethod
    def one(tag,m):
        t=Commitwait282.FOLDER/tag/'trial'
        Commitwait282.require(Commitwait282.rd(t/'config.json')['MEMT_MAX_INFLIGHT_COMMITS']=='2','concurrency changed')
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Commitwait282.receipts(t,m)
        origin=c['clock281']['origin'];keys=Commitwait282.group([r for r in rows if r['op']=='commit'],lambda r:key(r['session']))
        work=Commitwait282.defaultdict(list)
        for h,tx in cmap.items():work[z['tx'][tx]['lane']].append((z['tx'][tx]['begin'][1],h,tx))
        Commitwait282.require(work.keys()==keys.keys(),'missing commit lane')
        result={}
        for lane,arr in work.items():
            for version,((_,h,tx),r) in enumerate(zip(sorted(arr),sorted(keys[lane],key=lambda x:x['start_ms']),strict=True),1):
                v=z['tx'][tx];u=c['tx'][tx]
                Commitwait282.require(version==r['published_version'] and r['input_tokens']==v['tokens'],'commit identity')
                lo=origin+round(r['start_ms']*Commitwait282.M);end=origin+round(r['end_ms']*Commitwait282.M)
                now=next(item[1] for item in heads[h] if item[0]==choice[h])
                times=[lo,u['begin'][0],v['begin'][0],v['begin'][1],u['begin'][1],u['publish'][0],v['enqueue'][0],
                       now,v['publish'][1],u['publish'][1],end]
                Commitwait282.require(all(x<=y for x,y in zip(times,times[1:])) and abs((end-lo)/Commitwait282.M-r['duration_ms'])<.001,'commit wall time')
                names=['before_begin','begin_wait','worker_begin','begin_reply','segments','publish_in','wait_to_first_choice',
                       'chosen_to_published','publish_out','close_after_publish']
                values={k:round((y-x)/Commitwait282.M,4) for k,x,y in zip(names,times,times[1:])}
                Commitwait282.require(abs(sum(values.values())-r['duration_ms'])<.001,'duration conservation')
                peers=[(y['begin'][1],y['publish'][0]) for k,y in z['tx'].items() if k!=tx]
                a,b=u['begin'][0],v['begin'][0]
                bins=Commitwait282.occupancy(a,b,peers)
                later=[(ta,tb) for ta,tb in peers if a<ta<b]
                other_begins=sum(a<u0['begin'][0] and y['begin'][1]<b for k,y in z['tx'].items()
                                 if k!=tx for u0 in (c['tx'][k],))
                record=dict(arm=Commitwait282.LABELS[Commitwait282.MODES.index(m)],version=version,tokens=v['tokens'],duration_ms=round((end-lo)/Commitwait282.M,4),
                        **values,open_two_ms=round(bins[2]/Commitwait282.M,4),open_one_ms=round(bins[1]/Commitwait282.M,4),open_zero_ms=round(bins[0]/Commitwait282.M,4),
                        overlapping_peer_admits=len(later),later_calls_admitted_first=other_begins,
                        publish_ms=round((u['publish'][1]-u['publish'][0])/Commitwait282.M,4))
                uid=(r['session_key'],r['turn'])
                Commitwait282.require(uid not in result,'duplicated commit')
                result[uid]=(record,r['payload_sha256'])
        Commitwait282.require(len(result)==64,'commit support')
        return result



    @staticmethod
    def run(tag='e',out=OUT):
        raw=[Commitwait282.one(tag,m) for m in Commitwait282.MODES]
        Commitwait282.require(all(v.keys()==raw[0].keys() for v in raw),'unpaired commits')
        for uid in raw[0]:
            Commitwait282.require(len({(v[uid][1],v[uid][0]['tokens'],v[uid][0]['version']) for v in raw})==1,'commit workload drift')
        table=[];summary=[];pairs=[]
        for i,x in enumerate(raw):
            d=Commitwait282.FOLDER/tag/'trial'/Commitwait282.MODES[i]
            old,new=[Commitwait282.rd(d/(k+'.json'))['/memt/stats']['capacity_observation'] for k in ('before','after')]
            def delta(field):
                return new[field]-old[field]
            def begin(k):
                return new['admission_wait']['begin'][k]-old['admission_wait'].get('begin',{}).get(k,0)
            rejections={k:v-old['capacity_refusals'].get(k,0) for k,v in new['capacity_refusals'].items()}
            count=rejections.get('transaction_capacity',0)
            Commitwait282.require(begin('count')==len(x)+count and sum(rejections.values())==count and
                    not any(delta(k) for k in ('capacity_retries','capacity_timeouts','capacity_retry_successes')),
                    'retry identity or refusal class changed')
            vals=[v for v,_ in x.values()]
            table.extend(vals)
            peak=max(vals,key=lambda q:q['duration_ms'])
            client_total=sum(v['begin_wait']+v['worker_begin']+v['begin_reply'] for v in vals)
            Commitwait282.require(client_total>=begin('total_ms')-.05,'double counted admission')
            summary.append(dict(arm=Commitwait282.LABELS[i],n=len(vals),peaked=peak,begin_attempts=begin('count'),
                  transaction_capacity=count,server_retries=delta('capacity_retries'),
                  server_admission_ms=round(begin('total_ms'),3),client_begin_total_ms=round(client_total,3),
                  outside_admission_ms=round(client_total-begin('total_ms'),3),
                  p50=Commitwait282.quant((v['duration_ms'] for v in vals),.5),p95=Commitwait282.quant((v['duration_ms'] for v in vals),.95),
                  p99=Commitwait282.quant(v['duration_ms'] for v in vals),begin_wait_total=round(sum(v['begin_wait'] for v in vals),4),
                  two_open_total=round(sum(v['open_two_ms'] for v in vals),4),
                  waited_gt1s=sum(v['begin_wait']>1000 for v in vals),later_arrivals_passed=sum(v['later_calls_admitted_first']>0 for v in vals)))
        for i,j in [(0,1),(3,2)]:
            arms=[(raw[i][u][0],raw[j][u][0]) for u in raw[i]]
            peak=max(arms,key=lambda p:p[1]['duration_ms']-p[0]['duration_ms'])
            pairs.append(dict(pair=Commitwait282.LABELS[i]+'-'+Commitwait282.LABELS[j],n=len(arms),slower=sum(b['duration_ms']>a['duration_ms'] for a,b in arms),
                   slower_gt1s=sum(b['duration_ms']-a['duration_ms']>1000 for a,b in arms),
                   faster_gt1s=sum(a['duration_ms']-b['duration_ms']>1000 for a,b in arms),
                   max_increase_ms=round(peak[1]['duration_ms']-peak[0]['duration_ms'],4),
                   original=peak[0],candidate=peak[1]))
        result=dict(arms=summary,paired=pairs,begin_overlap_is_not_proof_of_rejection=True)
        if out:Commitwait282.save(out/'commit_spans.csv',table);Commitwait282.save(out/'commit_wait.json',result)
        return result


if __name__=='__main__':
    x=Commitwait282.run()
    for a in x['arms']:
        print(a['arm'],a['p50'],a['p95'],a['p99'],a['waited_gt1s'],a['peaked']['begin_wait'],a['peaked']['open_two_ms'])
    print(x['paired'][1])
