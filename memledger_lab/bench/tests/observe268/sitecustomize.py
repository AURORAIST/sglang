import os,sys
if os.environ.get('MEMT_TRACE268'):
    from importlib.machinery import PathFinder
    import hashlib,json,zipfile
    from pathlib import Path
    root=Path(os.environ['MEMT_TRACE268'])
    snap=root.parent/'runtime.zip'
    prefix='sglang.srt.memory.runtime.'
    names={prefix+x for x in ('service','worker_sessions','executor','admission','features','control','http')}
    class Loader:
        def __init__(self,loader):self.loader=loader
        def create_module(self,spec):return self.loader.create_module(spec)
        def exec_module(self,module):
            name=module.__name__
            if name in names:
                f=name.rsplit('.',1)[1]+'.py'
                with zipfile.ZipFile(snap) as arc:data=arc.read(f)
                code=compile(data,module.__file__,'exec',dont_inherit=True)
                exec(code,module.__dict__)
                with (root/('imports.'+str(os.getpid())+'.jsonl')).open('a') as out:
                    print(json.dumps(dict(file=f,digest=hashlib.sha256(data).hexdigest())),file=out)
                if name.endswith('.admission'):
                    from shape268 import Shape268
                    attach = Shape268.attach
                    attach(module,root)
                return
            self.loader.exec_module(module)
            loop=module.Scheduler.event_loop_normal
            def observe(s,*args,**kw):
                from shape268 import Shape268
                install = Shape268.install
                install(s,root)
                return loop(s,*args,**kw)
            module.Scheduler.event_loop_normal=observe
    class Finder:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname not in names and fullname!='sglang.srt.managers.scheduler':return None
            spec=PathFinder.find_spec(fullname,path)
            if spec:spec.loader=Loader(spec.loader)
            return spec
    sys.meta_path.insert(0,Finder)
