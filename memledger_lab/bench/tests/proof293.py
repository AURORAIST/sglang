"""File identity for future isolated runs. Inspection never starts or contacts a server."""
import hashlib, json, os, time, zipfile, tempfile
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
require = Real273.require
sha = Real273.sha
rd = Real273.rd
save = Real273.save

HERE=Path(__file__).resolve().parent
OUT=ROOT/'docs/research/293-source-contract'
ARCHIVE=LAB/'results/joint290/a'
OVERLAY=ROOT/'overlay/python'
RUNTIME=ROOT.parent/'sglang-0.5.16/python'
ENTRY=HERE/'controller290.py'
MODULES=tuple('sglang.srt.'+n for n in (
    'managers.scheduler','managers.schedule_batch','managers.schedule_policy',
    'memory.scheduler.fair_guard','memory.params','memory.mount','memory.system','memory.scheduler.vdq','memory.scheduler.service_plan',
    'memory.runtime.service','memory.runtime.worker_sessions','memory.runtime.executor','memory.runtime.features',
    'memory.runtime.admission','memory.runtime.control','memory.runtime.http'))
NEEDED=('controller262.py','native274.py','wire277.py','client277.py','trace263.py','route257.py',
    'observe277/sitecustomize.py','shape266.py','preflight276.py','real273.py','windows273.py')
DRIVER=('pipeline.py','bench/scripts/start_nano.sh','bench/python/runner.py','bench/python/workload.py',
        'bench/python/client.py','bench/python/workload.py','pipeline.py','bench/python/report.py')


class Proof293:
    Real273 = Real273
    ARCHIVE = ARCHIVE
    DRIVER = DRIVER
    ENTRY = ENTRY
    HERE = HERE
    LAB = LAB
    MODULES = MODULES
    NEEDED = NEEDED
    OUT = OUT
    OVERLAY = OVERLAY
    Path = Path
    ROOT = ROOT
    RUNTIME = RUNTIME
    hashlib = hashlib
    json = json
    os = os
    rd = rd
    require = require
    save = save
    sha = sha
    tempfile = tempfile
    time = time
    zipfile = zipfile

    @staticmethod
    def read_regular(path,tree):
        Proof293.require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(tree.resolve()),
                'unexpected source path '+path.name)
        Proof293.require(0<path.stat().st_size<4*1024*1024,'unbounded or empty snapshot source '+path.name)
        return path.read_bytes()



    @staticmethod
    def digest(content):return Proof293.hashlib.sha256(content).hexdigest()



    @staticmethod
    def collect(entry,extra=()):
        entry=Proof293.Path(entry).resolve()
        Proof293.require(entry==Proof293.ENTRY and Proof293.HERE.parent==Proof293.LAB/'bench','wrong experimental controller')
        files=[entry,Proof293.Path(__file__).resolve(),*(Proof293.HERE/n for n in Proof293.NEEDED),*(Proof293.LAB/n for n in Proof293.DRIVER),
               Proof293.OVERLAY/'sglang/srt/memory/ledger/cost.py',*extra]
        blobs={};sources={};runtime={}
        for f in sorted(set(files)):
            data=Proof293.read_regular(f,Proof293.ROOT)
            if f.suffix=='.py':compile(data,str(f),'exec')
            rel=f.relative_to(Proof293.ROOT).as_posix()
            sources[rel]=Proof293.digest(data);blobs['project/'+rel]=data
        for name in Proof293.MODULES:
            rel=Proof293.Path(*name.split('.')).with_suffix('.py')
            a=Proof293.read_regular(Proof293.OVERLAY/rel,Proof293.OVERLAY);b=Proof293.read_regular(Proof293.RUNTIME/rel,Proof293.RUNTIME)
            Proof293.require(a==b,'different overlay and runtime files '+name)
            runtime[name]=Proof293.digest(a);blobs['runtime/'+rel.as_posix()]=a
        Proof293.require(len(runtime)==len(Proof293.MODULES) and len(blobs)==len(sources)+len(Proof293.MODULES),'nonunique source inventory')
        return dict(schema='source293.v1',controller=str(entry.relative_to(Proof293.ROOT)),sources=sources,
                    modules=runtime,bytecode_attested=False,model_content_attested=False),blobs



    @staticmethod
    def seal(path,entry,extra=()):
        contract,blobs=Proof293.collect(entry,extra)
        with Proof293.zipfile.ZipFile(path,'x',compression=Proof293.zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for k,v in blobs.items():z.writestr(k,v)
        sync=dict(**contract,archive_sha256=Proof293.sha(path),frozen_ns=Proof293.time.time_ns())
        Proof293.require(sync['controller'] in sync['sources'],'controller not in preflight')
        Proof293.verify(path,sync)
        return sync



    @staticmethod
    def verify(path,contract,activation=None):
        Proof293.require(contract['schema']=='source293.v1' and Proof293.sha(path)==contract['archive_sha256'],'sealed source archive changed')
        keys=contract['sources']
        Proof293.require(contract['controller']==str(Proof293.ENTRY.relative_to(Proof293.ROOT)) and contract['controller'] in keys and
                set(Proof293.MODULES)==contract['modules'].keys(),'controller or runtime coverage')
        actual,blobs=Proof293.collect(Proof293.ENTRY,[Proof293.ROOT/n for n in keys])
        Proof293.require(actual['sources']==keys and actual['modules']==contract['modules'],'preflight files changed')
        if activation is not None:
            observed=activation['modules']
            Proof293.require(observed==actual['modules'],'activation differs from sealed files')
        with Proof293.zipfile.ZipFile(path) as f:
            Proof293.require(len(f.namelist())==len(blobs) and set(f.namelist())==set(blobs),'archive membership')
            for k,v in blobs.items():
                Proof293.require(f.getinfo(k).file_size==len(v) and f.read(k)==v,'source archive content')
        return True



    @staticmethod
    def check(d,seal_hash,activation=None):
        Proof293.require(Proof293.sha(d/'source293.json')==seal_hash,'preflight seal changed')
        sealed=Proof293.rd(d/'source293.json')
        Proof293.require(Proof293.sha(d/'config.json')==sealed['trial_config_sha256'] and
                Proof293.sha(d/'settings.json')==sealed['trial_config_sha256'],'configuration drift')
        if sealed['manifest_sha256'] is not None:
            Proof293.require(Proof293.sha(d/'manifest.json')==sealed['manifest_sha256'] and
                    Proof293.rd(d/'manifest.json')['sources']==sealed['sources'],'manifest changed')
        return Proof293.verify(d/'sources293.zip',sealed,activation)



    @staticmethod
    def freeze(d,entry,extra,metadata):
        Proof293.require(not (d/'source293.json').exists() and not (d/'manifest.json').exists(),'refuse to replace trial history')
        contract=Proof293.seal(d/'sources293.zip',entry,extra)
        if metadata is not None:
            Proof293.require('sources' not in metadata,'ambiguous source list')
            Proof293.save(d/'manifest.json',dict(sources=contract['sources'],**metadata))
        contract.update(trial_config_sha256=Proof293.sha(d/'config.json'),
                        manifest_sha256=Proof293.sha(d/'manifest.json') if metadata is not None else None)
        Proof293.save(d/'source293.json',contract)
        out=Proof293.sha(d/'source293.json')
        Proof293.check(d,out)
        return out



    @staticmethod
    def audit(out=OUT):
        """Exercise the exact preflight on recorded inputs. Never emulate worker activation."""
        Proof293.require(__debug__ and Proof293.os.environ.get('CUDA_VISIBLE_DEVICES')=='','checked CPU process required')
        from evidence290 import Evidence290
        evidence = Evidence290.evidence
        from controller290 import Controller290
        freeze_sources = Controller290.freeze_sources
        verify_sources = Controller290.verify_sources
        _,identity=evidence()
        a=Proof293.rd(Proof293.ARCHIVE/'trial/loaded.json')
        prior=Proof293.rd(Proof293.ARCHIVE/'manifest.json')
        out.mkdir(exist_ok=True,parents=True)
        with Proof293.tempfile.TemporaryDirectory(dir=out,prefix='source-check-') as tmp:
            p=Proof293.Path(tmp)
            for n in ('config.json','settings.json'):(p/n).write_bytes((Proof293.ARCHIVE/n).read_bytes())
            extra=[Proof293.ROOT/n for n in prior['sources'] if Proof293.Path(n).name!='controller277.py']
            tag=freeze_sources(p,extra,{k:v for k,v in prior.items() if k!='sources'})
            Proof293.require(verify_sources(p,tag),'unverified source archive')
            contract=Proof293.rd(p/'source293.json')
            mods=contract['modules']
            diff=sorted(k for k in set(mods)|set(a['modules']) if mods.get(k)!=a['modules'].get(k))
            old_rejected=False
            try:verify_sources(p,tag,a)
            except ValueError as err:
                if str(err)!='activation differs from sealed files':raise
                old_rejected=True
            Proof293.require(old_rejected==bool(diff) and diff==sorted(identity['differences_vs_disk']),'different source classifications')
            Proof293.require(Proof293.Path(contract['controller']).name=='controller290.py' and
                    str(Proof293.ENTRY.relative_to(Proof293.ROOT)) in Proof293.rd(p/'manifest.json')['sources'] and
                    str(Proof293.HERE.relative_to(Proof293.ROOT)/'controller277.py') not in contract['sources'],'actual entry missing')
            refused=False
            try:freeze_sources(p,extra,None)
            except ValueError as err:
                if str(err)!='refuse to replace trial history':raise
                refused=True
            Proof293.require(refused and verify_sources(p,tag),'source overwrite accepted')
            result=dict(schema='source293.audit.v1',controller=contract['controller'],verified_files=len(contract['sources']),
                 verified_module_pairs=len(mods),prior_activation_rejected=old_rejected,differences=diff,
                 prevents_overwrite=refused,before_run_missing_actual_entry=not identity['controller_pinned_before_run'],
                 enforced_files=contract['sources'],modules=mods,archive_retained=False,actual_trial_started=False,
                 bytecode_attested=False,model_content_attested=False,performance_claim=False,historical_identity_replaced=False)
        Proof293.save(out/'summary.json',result)
        return result



if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    val=Proof293.audit()
    print(json.dumps({k:v for k,v in val.items() if k not in ('modules','enforced_files')},ensure_ascii=False))
