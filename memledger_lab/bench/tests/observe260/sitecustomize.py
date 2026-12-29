import os,sys
if os.environ.get('MEMT_TRACE260'):
    from importlib.machinery import PathFinder
    from pathlib import Path
    class Loader:
        def __init__(self,loader):self.loader=loader
        def create_module(self,spec):return self.loader.create_module(spec)
        def exec_module(self,module):
            self.loader.exec_module(module)
            if module.__name__.endswith('.admission'):
                from study260 import Study260
                attach = Study260.attach
                attach(module,Path(os.environ['MEMT_TRACE260']))
                return
            loop=module.Scheduler.event_loop_normal
            def observe(s,*args,**kwargs):
                from study260 import Study260
                install = Study260.install
                install(s,Path(os.environ['MEMT_TRACE260']))
                return loop(s,*args,**kwargs)
            module.Scheduler.event_loop_normal=observe
    class Finder:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname not in ('sglang.srt.managers.scheduler','sglang.srt.memory.runtime.admission'):return None
            spec=PathFinder.find_spec(fullname,path)
            if spec:spec.loader=Loader(spec.loader)
            return spec
    sys.meta_path.insert(0,Finder)
