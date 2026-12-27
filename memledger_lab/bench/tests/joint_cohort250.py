"""Section 250 ablation: compare the same visible cohort, including today's service."""
import joint_visible250 as g5
import torch
previous=g5.decision

def decision(mode,x):
    if mode!='cohort':return previous(mode,x)
    code=previous('progress',x)
    if code!='pass':return code
    if x['third'] and x['total_delta_ms']>g5.TOL:return 'cohort'
    return 'pass'

if __name__=='__main__':
    # Dedicated replay process only. The serving planner is never modified.
    g5.decision=decision
    for d,reason in [(-20,'pass'),(0,'pass'),(20,'cohort')]:
        x=dict(new_late=0,lost_gap_option=0,commit_slower=0,third=1,total_delta_ms=d)
        assert decision('cohort',x)==reason
        assert decision('cohort',{**x,'third':0})=='pass'
        assert decision('cohort',{**x,'commit_slower':1})=='commit'
    for scene in g5.SCENES:g5.run('cohort',scene)
    assert not torch.cuda.is_initialized()
    print('cuda_initialized',torch.cuda.is_initialized())

