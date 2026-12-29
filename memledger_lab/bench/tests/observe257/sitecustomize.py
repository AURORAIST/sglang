import os,sys
if os.environ.get('MEMT_TRACE257'):
    from importlib.machinery import PathFinder
    from pathlib import Path
    class Loader:
        def __init__(self,loader):self.loader=loader
        def create_module(self,spec):return self.loader.create_module(spec)
        def exec_module(self,module):
            self.loader.exec_module(module)
            loop=module.Scheduler.event_loop_normal
            def observe(s,*args,**kwargs):
                from route257 import Route257
                install = Route257.install
                install(s,Path(os.environ['MEMT_TRACE257']))
                return loop(s,*args,**kwargs)
            module.Scheduler.event_loop_normal=observe
    class Finder:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname!='sglang.srt.managers.scheduler':return None
            spec=PathFinder.find_spec(fullname,path)
            if spec:spec.loader=Loader(spec.loader)
            return spec
    sys.meta_path.insert(0,Finder)
