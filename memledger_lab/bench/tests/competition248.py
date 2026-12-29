"""Require an uncontested projected Commit opportunity in CPU replay."""
import csv,os
from pathlib import Path
from joint248 import Joint248
Joint = Joint248.Joint
base = Joint248.base

root=Path(os.environ['V'])
class Competition248:
    Joint248 = Joint248
    Joint = Joint
    Path = Path
    base = base
    csv = csv
    os = os
    root = root

    class Exclusive(Joint):
        def select(self,heads,live,selected,now,allow_decode):
            prior=set(self.moved)
            choice=super().select(heads,live,selected,now,allow_decode)
            fresh=self.moved-prior
            if not fresh:return choice
            rid,=fresh
            # Prioritize only when no second ready Commit can claim the same
            # projected opportunity. Native admission still recomputes capacity.
            other=[h for h in heads if h.commit and h.req.rid!=rid]
            self.competition.writerow([self.scene,rid,len(other),int(not other)])
            if not other:return choice
            self.moved.remove(rid)
            del self.waiting_moves[rid]
            self.used['changed']-=1
            self.used['competing']+=1
            return next(h for h in heads if h.req.rid==rid)


if __name__=='__main__':
    base.Retained=Exclusive
    with (root/'exclusive.cases').open('x') as f,(root/'exclusive.csv').open('x') as g,(root/'exclusive.receipts').open('x') as h,(root/'competition.csv').open('x') as k:
        Exclusive.writer=csv.writer(f)
        Exclusive.writer.writerow('scene time original protected commit live free head gap local peak due reason proposed slack_ms cost_ms remaining commit_ms window forecast'.split())
        Exclusive.detail=csv.writer(g)
        Exclusive.detail.writerow('scene commit query steps earliest_ms released old_write new_write commit_ms combined_ms kv_available kv_need reason joint_pass'.split())
        Exclusive.receipts=csv.writer(h)
        Exclusive.receipts.writerow('scene commit eligible_ms chosen_ms write transfer_s'.split())
        Exclusive.competition=csv.writer(k)
        Exclusive.competition.writerow('scene commit other_ready_commits accepted'.split())
        for sc in ('return','day','skew'):
            Exclusive.scene=sc
            base.run(root,Path(os.environ['PLAN'])/sc,'exclusive')
