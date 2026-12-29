"""Explicit experiment hook. Load the real installed modules. Never read archived code."""
import os,sys
abc = os.getenv('MEMT_ABC_RUN')
if abc or (os.getenv('MEMT_LAB_277') and os.getenv('MEMT_LAB_RECEIPTS_274')=='1'):
    from importlib.machinery import PathFinder
    from pathlib import Path
    import hashlib,json
    root=Path(abc or os.environ['MEMT_LAB_277'])
    targets={'sglang.srt.managers.scheduler','sglang.srt.memory.runtime.admission'}
    if abc:
        targets={'sglang.srt.managers.scheduler'}
    class Loader277:
        def __init__(self,orig):self.orig=orig
        def create_module(self,spec):return self.orig.create_module(spec)
        def exec_module(self,module):
            self.orig.exec_module(module)
            p=Path(module.__file__).resolve()
            with (root/'imports.jsonl').open('a') as f:
                print(json.dumps(dict(name=module.__name__,sha=hashlib.sha256(p.read_bytes()).hexdigest(),pid=os.getpid())),file=f)
            if module.__name__.endswith('.admission'):
                from wire277 import Wire277
                attach = Wire277.attach
                attach(module,root)
                return
            cls=module.Scheduler
            loop=cls.event_loop_normal
            def observed(s,*a,**kw):
                if abc:
                    from pipeline import Pipeline
                    activate = Pipeline.AbcBaseline().activate
                else:
                    from wire277 import Wire277
                    activate = Wire277.activate
                activate(s,root)
                return loop(s,*a,**kw)
            cls.event_loop_normal=observed
    class Finder277:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname not in targets:return None
            spec=PathFinder.find_spec(fullname,path)
            if spec:spec.loader=Loader277(spec.loader)
            return spec
    sys.meta_path.insert(0,Finder277)
