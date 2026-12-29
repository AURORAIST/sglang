"""Only active in a dedicated experiment interpreter with explicit directory."""
import os,sys
if os.environ.get("MEMT_OBSERVE_256"):
    from importlib.machinery import PathFinder
    from pathlib import Path
    import time
    root=Path(os.environ['MEMT_OBSERVE_256'])
    class Loader256:
        def __init__(self,orig): self.orig=orig
        def create_module(self,spec):return self.orig.create_module(spec)
        def exec_module(self,module):
            self.orig.exec_module(module)
            cls=module.Scheduler
            loop=cls.event_loop_normal
            def observed(s,*a,**kw):
                from probe256 import Probe256
                Recorder = Probe256.Recorder
                observe = Probe256.observe
                rank=s.ps.tp_rank
                r=Recorder(rank)
                tick=r.record
                next_check=0
                def record(*args):
                    nonlocal next_check
                    tick(*args)
                    now=time.monotonic_ns()
                    if now>=next_check:
                        next_check=now+1000000000
                        for i in (1,2,3):
                            if (root/f'snapshot{i}').exists() and not (root/f'r{rank}-{i}.json').exists():
                                r.dump(root/f'r{rank}-{i}.json')
                                break
                r.record=record
                with observe(s,r):
                    (root/f'rank{rank}.ready').write_text(str(os.getpid()))
                    return loop(s,*a,**kw)
            cls.event_loop_normal=observed
    class Finder256:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname!='sglang.srt.managers.scheduler':return None
            spec=PathFinder.find_spec(fullname,path)
            if spec:spec.loader=Loader256(spec.loader)
            return spec
    sys.meta_path.insert(0,Finder256)
