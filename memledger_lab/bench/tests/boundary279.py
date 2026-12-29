"""Check real scheduler membership, continuation feasibility and delivery critical paths."""
from collections import Counter,defaultdict
from bisect import bisect_right,bisect_left
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
rd = Real273.rd
records = Real273.records
sha = Real273.sha
save = Real273.save
require = Real273.require
quant = Real273.quant
halves = Real273.halves
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
receipts = Evidence277.receipts
MODES = Evidence277.MODES
M = Evidence277.M
from window278 import Window278
link = Window278.link
candidates = Window278.run
from ledger265 import Ledger265
key = Ledger265.key
ident = Ledger265.ident
OUT=ROOT/'docs/research/279-unified-boundary'


class Boundary279:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    LAB = LAB
    M = M
    MODES = MODES
    OUT = OUT
    ROOT = ROOT
    bisect_left = bisect_left
    bisect_right = bisect_right
    candidates = candidates
    defaultdict = defaultdict
    halves = halves
    ident = ident
    key = key
    link = link
    quant = quant
    rd = rd
    receipts = receipts
    records = records
    require = require
    save = save
    sha = sha

    @staticmethod
    def role_at(clock,terminal_end):
        # This classification uses only the physical result boundary, never future token counts.
        # Authorization, resident capacity and a public reply each have a separate receipt.
        return 'no_more_decode' if terminal_end is not None and terminal_end<=clock else 'needs_decode'



    @staticmethod
    def allow_chunk(*,slot_owned,new_chunk_owner,native_limit,prefix,full,global_limit=None):
        # This statement is valid at the adder after prefix matching. Before the prefix
        # is known a long prompt does not imply that its unmatched suffix must split.
        if global_limit is not None or prefix is None or full is None or native_limit is None:
            return 'unknown'
        if not (0<=prefix<full and native_limit>0):return 'unknown'
        if full-prefix<=native_limit:return 'no_slot_needed'
        if slot_owned or new_chunk_owner is not None:return 'slot_conflict'
        return 'requires_free_slot'



    @staticmethod
    def audit_one(tag,m):
        t=Boundary279.FOLDER/tag/'trial'
        rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Boundary279.receipts(t,m)
        joined=Boundary279.link(rows,c,fs)
        clock_end=[u[5] for u in bs]
        clock_start=[u[2] for u in bs]
        w=z['window274']
        terminal={}
        for i,entry,exit,seq,slot,items in w['batch']:
            for h,k,*a in items:
                if k!='C' and a[-1]:
                    Boundary279.require(h not in terminal,'repeated terminal')
                    terminal[h]=exit
        Boundary279.require(set(terminal)==outputs.keys(),'unclosed generation')
        present=Boundary279.Counter();occ=Boundary279.Counter();feed=Boundary279.Counter();events=[];adders=Boundary279.Counter()
        for seq,clock,allow,live,selected,hs,pick in w['search']:
            finished=[h for h in live if Boundary279.role_at(clock,terminal.get(h))=='no_more_decode']
            present['all_searches']+=1
            if finished:
                present['with_terminal']+=1
                present['finished_entries']+=len(finished)
                present['unchanged_if_slot_charged']+=sum(int(clock<joined[h][2]['end']) for h in finished)
                if len(finished)==len(live):
                    present['no_decode_work']+=1
                    present['offered_decode_without_work']+=int(bool(allow) and not selected)
                    present['chose_empty_decode']+=int(bool(allow) and not selected and pick is None)
                present['live_members_after']+=len(live)-len(finished)
        for n,h,owned,new,prefix,full,limit,nprev,result,admitted,post in z.get('adder278',[]):
            code=Boundary279.allow_chunk(slot_owned=owned,new_chunk_owner=new,native_limit=limit,prefix=prefix,full=full)
            adders['attempts']+=1
            adders['rejected']+=int(not admitted)
            if code=='slot_conflict':
                adders['conflicts']+=1
                adders['admitted_conflicts']+=int(admitted)
                adders['rejected_commits']+=int(not admitted and h in cmap)
            elif not admitted:adders['unexplained_rejections']+=1
            if admitted and (owned or new is not None):adders['accepted_while_slot_busy']+=1
            if not admitted:
                Boundary279.require(n<exec_choice[h] and h in cmap and result=='OTHER','reject without later commit dispatch')
                feed[h]+=1
        adders['distinct_retried']=len(feed)
        if z.get('retired278'):
            retire=z['retired278']
            Boundary279.require(len(retire)==228 and all(x[3] and x[1]<=x[2] for x in retire) and
                    {x[0] for x in retire}==set(outputs)|set(cmap),'retire mismatch')
            Boundary279.require({x[0] for x in z['internal278'] if x[2]}==set(cmap) and
                    sum(x[2] for x in z['internal278'])==len(cmap),'unbalanced internal route')
            Boundary279.require(len(z['internal278'])==sum(len(pieces[h]) for h in cmap),'missing commit stream identity')
        def overlap(a,b):
            start=Boundary279.bisect_right(clock_end,a)
            end=Boundary279.bisect_left(clock_start,b)
            return [(i,min(b,clock_end[i])-max(a,clock_start[i])) for i in range(start,end)]
        for uid,(r,ts,f) in joined.items():
            ix=outputs[uid];a,b=ix[-2:];u,v=ts[-2:]
            noext=not any(bs[i][8] for i in range(a+1,b))
            late=r['gaps_ms'][-1]>55
            lost=late and max(r['gaps_ms'][:-1],default=0)<=55
            first=Boundary279.halves(r)[0]
            occ['final_late']+=int(late)
            occ['first_miss_final']+=int(lost)
            occ['first_ok_only_final']+=int(lost and first)
            if not (noext and late):continue
            begin,end=f['start'],f['end']
            Boundary279.require(bs[b][4]<=begin<=end<=v,'ordering')
            occupied=overlap(begin,end)
            work=sum(x for i,x in occupied if bs[i][8])
            dec=sum(x for i,x in occupied if not bs[i][8])
            kinds=''.join(sorted(set(''.join(bs[i][8] for i,x in occupied)))) or 'none'
            occ['late_noext']+=1;occ['later_'+kinds]+=1
            occ['first_miss_final_noext']+=int(lost)
            occ['only_final_missed_noext']+=int(lost and first)
            occ['crossed_during_confirm']+=int(begin-u<=55*Boundary279.M<end-u)
            occ['confirm_over_55']+=int(end-begin>55*Boundary279.M)
            occ['extend_over_half']+=int(2*work>end-begin)
            Boundary279.require(0<=work+dec<=end-begin,'double charged')
            calls=f.get('controls',[])
            values={x:sum(y1-y0 for k,y0,y1,*_ in calls if x==k) for x in ('fence','status')}
            ext={x:sum(duration for k,y0,y1,*_ in calls if x==k for i,duration in overlap(y0,y1) if bs[i][8])
                 for x in ('fence','status')}
            events.append(dict(run=tag,arm=m,prior_pass=first,prior_gap_ok=lost,kind=kinds,
                  gap_ms=round(r['gaps_ms'][-1],4),confirm_ms=round((end-begin)/Boundary279.M,4),extend_ms=round(work/Boundary279.M,4),
                  decode_ms=round(dec/Boundary279.M,4),other_ms=round((end-begin-work-dec)/Boundary279.M,4),
                  **{x+'_ms':round(y/Boundary279.M,4) if calls else None for x,y in values.items()},
                  **{x+'_overlap_ms':round(y/Boundary279.M,4) if calls else None for x,y in ext.items()}))
        return dict(run=tag,arm=m,membership=dict(present),admission=dict(adders),final=dict(occ),
                    p50_ext_during_confirm=Boundary279.quant((e['extend_ms'] for e in events),.5)),events


    @staticmethod
    def run():
        arms=[];events=[]
        for tag in ('a','b'):
            for m in (Boundary279.MODES[0],Boundary279.MODES[3]):
                arm,items=Boundary279.audit_one(tag,m)
                arms.append(arm);events+=items
        Boundary279.save(Boundary279.OUT/'overlap.csv',events)
        totals={k:dict(sum((Boundary279.Counter(a[k]) for a in arms),Boundary279.Counter())) for k in ('membership','admission','final')}
        by_kind=Boundary279.Counter(e['kind'] for e in events)
        detail=[x for x in events if x['status_ms'] is not None]
        first=[x for x in events if x['prior_pass'] and x['prior_gap_ok']]
        result=dict(arms=arms,totals=totals,by_kind=dict(by_kind),n=len(events),detail=len(detail),only_final=len(first),
            detail_overlaps={kind:sum(2*x[kind+'_overlap_ms']>x[kind+'_ms'] for x in detail) for kind in ('status','fence')},
            importance='observed overlap only',online_edits=False,performance_claim=False)
        Boundary279.save(Boundary279.OUT/'summary.json',result)
        return result


if __name__=='__main__':
    result=Boundary279.run()
    print({k:v for k,v in result.items() if k!='arms'})
