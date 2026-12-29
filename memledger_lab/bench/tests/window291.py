"""Receipt-only window audit. Rebuild live streams from actual native output advances.
Legacy 288 is kept intact for reproduction. Never import a model server, allocate a slot or submit work.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
from real273 import Real273
require = Real273.require
rd = Real273.rd
records = Real273.records
save = Real273.save
sha = Real273.sha
quant = Real273.quant
ttft = Real273.ttft
halves = Real273.halves
ROOT = Real273.ROOT
from evidence277 import Evidence277
receipts = Evidence277.receipts
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
from evidence290 import Evidence290
SPEC = Evidence290.SPEC
PLANNER = Evidence290.PLANNER
T = Evidence290.T
evidence = Evidence290.evidence
from window278 import Window278
link = Window278.link
from batch287 import Batch287
Step = Batch287.Step
from packed288 import Packed288
PackedModel = Packed288.PackedModel
_batch_map = Packed288._batch_map

OUT=ROOT/'docs/research/291-window-correction'
SPLITS={'legacy':(('e',),('f','g')), 'joint290':(('r12',),('r34',))}


class Window291:
    Batch287 = Batch287
    Evidence277 = Evidence277
    Evidence290 = Evidence290
    Packed288 = Packed288
    Real273 = Real273
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    M = M
    MODES = MODES
    OUT = OUT
    PLANNER = PLANNER
    PackedModel = PackedModel
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    SPLITS = SPLITS
    Step = Step
    T = T
    _batch_map = _batch_map
    defaultdict = defaultdict
    evidence = evidence
    halves = halves
    json = json
    link = link
    quant = quant
    rd = rd
    receipts = receipts
    records = records
    require = require
    save = save
    sha = sha
    ttft = ttft

    @staticmethod
    def check_inputs():
        spec=Window291.rd(Window291.SPEC/'spec.json')
        hashes=spec['observed_costs']['hashes'] | {'arrival_pins.json':spec['arrival_study']['pin_sha256']}
        result={}
        for tag,name in zip('efg',['arrival','attempt','preview'],strict=True):
            f=Window291.SPEC/(name+'_pins.json')
            Window291.require(Window291.sha(f)==hashes[f.name],'archive manifest changed')
            files=Window291.rd(f)[tag]
            for rel,digest in files.items():
                p=Window291.FOLDER/tag/rel
                Window291.require(p.resolve().is_relative_to(Window291.FOLDER/tag) and not p.is_symlink() and Window291.sha(p)==digest,'archive drift '+rel)
            Window291.require(Window291.rd(Window291.FOLDER/tag/'trial/loaded.json')['modules'][Window291.PLANNER]==spec['observed_costs']['planner_sha256'],
                    'historical planner drift')
            result[tag]=len(files)
        _,ident=Window291.evidence()
        result['joint290']=ident['raw_files']
        return result



    @staticmethod
    def quote(model,steps,width):
        # Width always means streams needing another Decode before this selection.
        # A first token is priced separately. No number of prompt tokens can stand in for width.
        target=['run']
        if any(x.role=='Q' for x in steps):target.append('first')
        if width:target.append('next')
        if not steps and not width:return 'empty'
        missing=[k for k in target if model.quote(steps,width,k) is None]
        return 'unknown_'+'_'.join(missing) if missing else 'estimate'



    @staticmethod
    def preview_cost(model,z,live_by_idx,batch_of,choice,cmap):
        """Only g has a pre-selection preview. Use past prefix receipts plus this search's options.
        Actual acceptance/dispatch is used solely to test the already evaluated proposal.
        """
        w=z['window274'];counts=Window291.Counter();pending={};pending_more=set();cur=None;prior={}
        ads={r[0]:r for r in z['adder278']}
        info=z['preview_info286']
        Window291.require(info['supported'] and info['radix_off'] and info['page_size']==1 and not info['forced_miss']
                and info['session']=='StreamingSession' and 'preview_failure286' not in z, 'unsupported preview')
        for s,p in zip(w['search'],z['preview286'],strict=True):
            seq,stamp,allow,visible,selected,heads,winner=s
            i=batch_of[seq]
            Window291.require(seq==p[0] and stamp<=p[1]<=p[2] and set(live_by_idx[i])<=set(visible),'selection snapshot')
            if i!=cur:
                pending={};pending_more=set()
                for j in range(0 if cur is None else cur,i):
                    for rid,role,_,a,b,full,cap,*_ in w['batch'][j][-1]:
                        if role=='C' and b<full:prior[rid]=(b,full,cap)
                        else:prior.pop(rid,None)
                cur=i
            width=len(live_by_idx[i])
            roles={r[0]:'C' if r[1] else 'Q' for r in heads}
            Window291.require(len(roles)==len(p[4]) and set(roles)=={x[0] for x in p[4]},'option coverage')
            prefix=[];occupied=p[3] is not None;unknown=False
            for h in selected:
                if h in pending:
                    u=pending[h]
                elif h in prior:
                    done,full,limit=prior[h]
                    Window291.require(limit==128 and full>done,'prior fragment')
                    u=Window291.Step.commit(min(limit,full-done),first=False,more=full-done>limit)
                else:u=None
                if u is None:unknown=True
                else:
                    prefix.append(u)
                    if h in pending and pending[h].role=='C' and h in pending_more:occupied=True
                    if h in prior and prior[h][1]-prior[h][0]>prior[h][2]:occupied=True
            counts['searches']+=1
            counts['terminal_still_listed']+=len(set(visible)-set(live_by_idx[i]))
            for opt in p[4]:
                h,lane,full,limit,reason,matched,step,version,held,*rest=opt
                counts['options']+=1
                role=roles[h];item=None;needs=False
                Window291.require(lane and rest[-1] and (h in cmap)==(role=='C'),'owner or role')
                if role=='Q':
                    receipt=z['arrival281']['receipts'][h]
                    Window291.require((receipt['lane'],receipt['instance'],receipt['version'])==(lane,rest[-1],version),
                            'preview generation mismatch')
                    if reason=='resident_prefix':Window291.require(held==version,'stale MEM prefix')
                else:Window291.require(z['tx'][cmap[h]]['lane']==lane,'commit preview lane')
                if step is None or matched is None:
                    status='unknown_length'
                else:
                    needs=full-matched>step
                    Window291.require(step>0 and ((role=='Q' and not needs and limit is None) or
                            (role=='C' and limit==128)), 'unanalyzed shape')
                    item=Window291.Step.query(step) if role=='Q' else Window291.Step.commit(step,first=True,more=needs)
                    if needs and occupied:status='slot_conflict'
                    elif unknown:status='unknown_prefix'
                    else:status=Window291.quote(model,tuple(prefix+[item]),width)
                counts['quote_'+status]+=1
                if h!=winner:continue
                counts['winner']+=1
                accepted=choice.get(h)==seq
                Window291.require(seq in ads and ads[seq][1]==h and bool(ads[seq][9])==accepted,'adder receipt')
                if not accepted:
                    counts['refused']+=1
                    Window291.require(status=='slot_conflict','unexplained refusal')
                    continue
                counts['accepted']+=1
                Window291.require(item is not None and status!='slot_conflict' and ads[seq][4:7]==[matched,full,limit],
                        'actual prefix readback')
                actual=next(x for x in w['batch'][i][-1] if x[0]==h)
                Window291.require((actual[1],actual[3],actual[4]-actual[3])==(role,matched,step),'physical confirmation')
                pending[h]=item
                if needs:pending_more.add(h)
        Window291.require(counts['accepted']==len(choice) and counts['winner']==counts['accepted']+counts['refused'],'choice count')
        return dict(counts)



    @staticmethod
    def backlog(joined,heads,choice,z,batch_of,live_by_idx,pieces):
        scores={seq:(score,active,d) for seq,score,active,extra,d in z['decisions278']}
        totals=Window291.defaultdict(Window291.Counter)
        unique=Window291.defaultdict(set)
        for h,(r,ts,f) in joined.items():
            group='over_1s' if Window291.ttft(r)>1000 else ('late_120_to_1000' if not Window291.halves(r)[0] else 'within_120')
            x=totals[group]; x['queries']+=1
            x['native_extend_over128']+=pieces[h][0][1]>128
            x['active_on_first_search']+=bool(live_by_idx[batch_of[heads[h][0][0]]])
            for seq,t,arr,fee,nlive,nprefix,picked,due in heads[h]:
                if seq==choice[h]:
                    Window291.require(picked,'final selection')
                    x['picked_past_due']+=int(t>due)
                    break
                sc,active,dec=scores[seq];label=sc['selected']
                x['observations']+=1;x[label]+=1
                if label!='decode':continue
                i=batch_of[seq]
                x['next_batch_decode']+=int(not z['batches'][i][8])
                x['decode_after_due']+=int(t>due)
                x['decode_best_loss_zero']+=int(sc['best_loss']==0)
                x['late_decode_zero']+=int(t>due and sc['best_loss']==0)
                unique[group].add(i)
                left=[last+55*Window291.M-t for rid,last,_,failed in active if rid in live_by_idx[i] and not failed and last is not None and last+55*Window291.M>=t+dec]
                if left:
                    x['fresh_decode_budget']+=1
                    x['head_quote_and_decode_exceed']+=int(fee+dec>min(left))
        for k in totals:totals[k]['distinct_next_batches']=len(unique[k])
        return {k:dict(x) for k,x in totals.items()}



    @staticmethod
    def scan(tag,m,model,training):
        t=Window291.FOLDER/tag/'trial' if tag in ('e','f','g') else Window291.T
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Window291.receipts(t,m)
        q=Window291.link(rows,c,fs);w=z['window274'];batch_of=Window291._batch_map(w)
        tally=Window291.Counter();first_by=Window291.defaultdict(Window291.Counter);costs=Window291.defaultdict(Window291.Counter)
        live={};old=set();seen=set();completed=set();live_by_idx={};errors=Window291.defaultdict(list);missed=Window291.defaultdict(Window291.Counter)
        for i,entry,exit,seq,slot,parts in w['batch']:
            b=bs[i];start=b[0];width=len(live);steps=[];first=[];nexts=[];deadlines=[];bad=[]
            live_by_idx[i]=tuple(live)
            late_labels=set()
            tally['batches']+=1;tally['legacy_width_wrong']+=int(old!=set(live))
            tally['peak']=max(tally['peak'],width)
            if not b[8]:
                Window291.require(set(live)=={h for h,role,*_ in parts if role=='D'} and width==b[7],'Decode membership')
                tally['verified_decode_members']+=width
            # These are labels only. Every member is checked. No averaging across active streams.
            for h,count in live.items():
                r,times,f=q[h]
                Window291.require(0<count<len(times) and outputs[h][count-1]<i<=outputs[h][count],'native progress')
                nexts.append(times[count]-start)
                deadlines.append(bs[outputs[h][count-1]][4]+55*Window291.M)
                bad.append(r['gaps_ms'][count-1]>55)
                if bad[-1]:
                    prev=outputs[h][count-1];nxt=outputs[h][count]
                    if times[count-1]+55*Window291.M<start:late_labels.add('already_expired')
                    if nxt==outputs[h][-1]:late_labels.add('terminal')
                    if prev+1<i:late_labels.add('prior_intervening_batch')
                    if nxt>i+int(bool(b[8])):late_labels.add('later_batch_before_decode')
                    if times[count]-bs[nxt][4]>55*Window291.M:late_labels.add('delivery_over_55')
                    if bs[nxt][4]-bs[prev][4]>55*Window291.M:late_labels.add('result_span_over_55')
            for h,role,prefix,a,end,full,limit,n0,n1,done in parts:
                if role=='C':
                    steps.append(Window291.Step.commit(end-a,first=h not in seen,more=end<full));seen.add(h)
                    continue
                r,times,f=q[h]
                Window291.require(h not in completed and n1==n0+1 and outputs[h][n0]==i and times[n0]>=entry,
                        'token receipt')
                if role=='Q':
                    Window291.require(h not in live and n0==0 and end==full and limit is None,'unexpected query split')
                    steps.append(Window291.Step.query(end-a));first.append(times[0]-start)
                    k='with_commit' if 'C' in b[8] else ('multi_query' if len(b[8])>1 else 'single_query')
                    x=first_by[k];x['queries']+=1;x['missed']+=not Window291.halves(r)[0]
                    x['legacy_attempt_misses']+=r['ttft_ms']>120
                    x['direct_over_120']+=times[0]-start>120*Window291.M
                    if not done:old.add(h)
                else:
                    Window291.require(role=='D' and live.get(h)==n0,'decode participant mismatch')
                    tally['official_gaps']+=1;tally['official_gap_misses']+=r['gaps_ms'][n0-1]>55
                if done:
                    Window291.require(n1==len(times) and f['success'],'unconfirmed terminal')
                    live.pop(h,None);completed.add(h)
                else:live[h]=n1
            tally['legacy_peak']=max(tally['legacy_peak'],len(old))
            values={'run':b[4]-b[2]}
            if first:values['first']=max(first)
            if nexts:values['next']=max(nexts)
            for kind,ns in values.items():
                Window291.require(ns>0,'invalid measured duration')
                if training:
                    model.add((tag,m,i),tuple(steps),width,kind,ns)
                    continue
                name='next_after_extend' if kind=='next' and steps else ('next_decode' if kind=='next' else kind)
                x=costs[name];x['total']+=1
                est=model.quote(tuple(steps),width,kind)
                if est is None:
                    x['unknown']+=1
                    if kind=='next':
                        x['unknown_with_late']+=int(any(bad))
                        if any(bad):missed[name+'_unknown']['+'.join(sorted(late_labels)) or 'other']+=1
                    continue
                x['known']+=1;x['p95_exceeded']+=ns>est.p95_ns
                errors[name].append(abs(ns-est.median_ns)/Window291.M)
                if kind=='next':
                    flagged=start+est.p95_ns>min(deadlines)
                    x[('flag_' if flagged else 'clear_')+('late' if any(bad) else 'ok')]+=1
                    if not flagged and any(bad):missed[name+'_false_negative']['+'.join(sorted(late_labels)) or 'other']+=1
        Window291.require(not live and completed==set(q) and tally['verified_decode_members']==tally['official_gaps']==
                sum(len(r['gaps_ms']) for r in rows if r['op']=='query'),'live-set conservation')
        Window291.require(sum(x['queries'] for x in first_by.values())==len(q)==164 and
                sum(x['missed'] for x in first_by.values())==met['first_only']+met['both'] and
                tally['official_gap_misses']==sum(g>55 for r in rows if r['op']=='query' for g in r['gaps_ms']),
                'official denominator')
        tally['current_left']=len(live);tally['legacy_left']=len(old)
        for name,x in costs.items():
            Window291.require(x['total']==x['known']+x['unknown'],'estimate coverage')
            if name.startswith('next'):
                Window291.require(x['known']==sum(x[a+'_'+b] for a in ('flag','clear') for b in ('ok','late')),'risk denominator')
        return dict(tag=tag,mode=m,training=training,counts=dict(tally),first_by_kind=dict(first_by),
            error_labels=dict(missed),predictions=dict(costs),abs_error_p95_ms={k:Window291.quant(v,.95) for k,v in errors.items()},
            queue=Window291.backlog(q,heads,choice,z,batch_of,live_by_idx,pieces),
            previews=Window291.preview_cost(model,z,live_by_idx,batch_of,choice,cmap) if tag=='g' else {})



    @staticmethod
    def combine(parts):
        totals=Window291.Counter();peaks=Window291.Counter();forecast=Window291.defaultdict(Window291.Counter);back=Window291.defaultdict(Window291.Counter)
        first=Window291.defaultdict(Window291.Counter);previews=Window291.Counter();missed=Window291.defaultdict(Window291.Counter)
        for a in parts:
            for k,v in a['counts'].items():
                if 'peak' in k:peaks[k]=max(peaks[k],v)
                else:totals[k]+=v
            for src,dest in (('predictions',forecast),('queue',back),('first_by_kind',first),('error_labels',missed)):
                for k,val in a[src].items():dest[k].update(val)
            previews.update(a['previews'])
        return dict(counts={**totals,**peaks},forecast=dict(forecast),queue=dict(back),first=dict(first),preview=dict(previews),error_labels=dict(missed))



    @staticmethod
    def run(out=OUT):
        pins=Window291.check_inputs()
        batches=[];groups={}
        selections={'e':Window291.MODES,'f':Window291.MODES,'g':Window291.MODES[:2],'r12':Window291.MODES[:2],'r34':Window291.MODES[2:]}
        for cohort,(training,checking) in Window291.SPLITS.items():
            model=Window291.PackedModel(range(8,129),minimum=3)
            for train,tags in ((True,training),(False,checking)):
                for tag in tags:
                    for m in selections[tag]:batches.append(Window291.scan(tag,m,model,train))
                    groups[tag]=Window291.combine([a for a in batches if a['tag']==tag])
                if train:model.freeze()
        groups['joint290']=Window291.combine([a for a in batches if a['tag'] in ('r12','r34')])
        Window291.require(groups['g']['preview']['options']==6944 and groups['g']['preview']['accepted']==456,'preview scope')
        outdata=dict(schema='window291.v1',observed_only=True,forecast_use='retrospective realized batch only',
            raw_files_verified=pins,benefit_claim=False,hard_guarantee=False,full_day=False,
            groups=groups,arms=batches)
        if out is not None:
            Window291.save(out/'window.json',outdata)
            Window291.save(out/'membership.csv',[dict(run=a['tag'],mode=a['mode'],**a['counts']) for a in batches])
        return outdata



if __name__=='__main__':
    doc=Window291.run()
    print(json.dumps({k:v['counts'] for k,v in doc['groups'].items()}))
    print(doc['groups']['g']['preview'])
    print(doc['groups']['joint290']['forecast'])
    print(doc['groups']['joint290']['queue']['over_1s'])

