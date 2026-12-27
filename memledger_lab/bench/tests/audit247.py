"""Trace only the outstanding deferred actions, using the planner's own score."""
import sys,os,csv
from pathlib import Path
from admission247 import Admission,base
root=Path(os.environ['V'])
class Inspect(Admission):
    def __init__(self,mode,log):
        super().__init__('bounded',log)
        self.tracked={}
    def select(self,heads,live,selected,now,allow_decode):
        pending=set(self.tracked).intersection(r.rid for r in self.queue.values())
        def profile(frame,event,arg):
            if event=='return' and frame.f_code.co_name=='_slo_first':
                scores=frame.f_locals['scored']
                for rid in pending:
                    row=next((k for k,h in scores if h is not None and h.req.rid==rid),None)
                    win=frame.f_locals['key']
                    ix=next((i for i,(a,b) in enumerate(zip(row,win)) if a!=b),-1) if row else -2
                    log.writerow([rid,round((now-self.tracked[rid])*1000,3),len(live),int(row is not None),'decode' if arg is None else arg.req.rid,ix,row,win])
        prev=sys.getprofile()
        if pending:sys.setprofile(profile)
        before=set(self.moved)
        try: choice=super().select(heads,live,selected,now,allow_decode)
        finally:
            if pending:sys.setprofile(prev)
        for rid in self.moved-before:self.tracked[rid]=now
        return choice
base.Retained=Inspect
Inspect.scene='return'
with (root/'scores.csv').open('x') as f,open(os.devnull,'w') as g:
    log=csv.writer(f);log.writerow('id ms live head winner first_diff commit_score winner_score'.split())
    Inspect.writer=csv.writer(g)
    base.run(root,Path(os.environ['PLAN'])/'return','inspect')
assert (root/'bounded/return.csv').read_bytes()==(root/'inspect/return.csv').read_bytes()
