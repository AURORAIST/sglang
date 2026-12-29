"""Separate late arrivals from launches made after a message timestamp."""
from analyze258 import Analyze258
from statistics import median
from collections import Counter
class Remaining258:
    @staticmethod
    def main():
        d = Analyze258.d
        read = Analyze258.read
        save = Analyze258.save
        modes = Analyze258.modes
        p=d/'trial'
        rows=[]
        for label in modes:
            f=read(p/(label+'.fences.json'));c=read(p/(label+'.client.json'))['records']
            for k,x in f.items():
                enq,at,end,stop,spans,out=x['trace'];t0,t1,n=c[k]
                prev,sent,m,start,done=out
                if t1-t0<=120000000:continue
                overlaps=[(max(0,min(b,at)-max(a,enq)),a,b,num) for a,b,mode,num in spans if 'EXTEND' in mode or 'MIXED' in mode]
                dt,a,b,num=max(overlaps,default=(0,None,None,0))
                timing='no_extend' if a is None else 'extend_running' if a<=enq else 'timestamp_first'
                def ms(v):return round(v/1e6,3)
                rows.append(dict(arm=label,client_ms=ms(t1-t0),sender_ms=ms(sent-prev),pre_poll_ms=ms(start-sent),
                     window_ms=ms(done-start),message_after_window_ms=ms(enq-done),arrival=timing,
                     launch_minus_message_ms=ms(a-enq) if a is not None else '',extend_overlap_ms=ms(dt),
                     queue_ms=ms(at-enq),fence_work_ms=ms(end-at),extend_bs=num))
        save(p/'remaining.csv',rows)
        for label in modes:
            z=[r for r in rows if r['arm']==label]
            print(label,len(z),Counter(r['arrival'] for r in z),'within window',sum(r['message_after_window_ms']<=0 for r in z))
            print('short window,ms',sum(r['window_ms']<=.25 for r in z),max(r['window_ms'] for r in z))


Remaining258.main()
