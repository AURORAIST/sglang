"""Check the exact pinned experimental overlay against both historical import receipts and today's sources."""
import ast,hashlib,json,zipfile
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
rd = Real273.rd
sha = Real273.sha
save = Real273.save
require = Real273.require
records = Real273.records
from continuation274 import Continuation274
OUT = Continuation274.OUT
PIN='3c42bbd4ae4c069393e95b8e65b8ed01c52752b3a8763da62c13d747d5c2a167'


class Provenance274:
    Continuation274 = Continuation274
    Real273 = Real273
    LAB = LAB
    OUT = OUT
    PIN = PIN
    Path = Path
    ROOT = ROOT
    ast = ast
    hashlib = hashlib
    json = json
    rd = rd
    records = records
    require = require
    save = save
    sha = sha
    zipfile = zipfile

    @staticmethod
    def run():
        rows=[]
        for n in ('wakeup268','chunk271e'):
            folder=Provenance274.LAB/'results'/n
            Provenance274.require(Provenance274.sha(folder/'runtime.zip')==Provenance274.PIN,'runtime zip drift')
            with Provenance274.zipfile.ZipFile(folder/'runtime.zip') as z:
                names=set(z.namelist())
                Provenance274.require(names=={v+'.py' for v in ('service','worker_sessions','executor','admission','features','control','http')},'runtime scope')
                hashes={k:Provenance274.hashlib.sha256(z.read(k)).hexdigest() for k in names}
                seen=set()
                for p in sorted((folder/'trial').glob('imports.*.jsonl')):
                    for x in Provenance274.records(p):
                        Provenance274.require(x['digest']==hashes[x['file']],'imported code drift')
                        seen.add(x['file'])
                Provenance274.require(seen==names,'partial imports')
                for f in sorted(names):
                    src=Provenance274.ROOT/'overlay/python/sglang/srt/memory/runtime'/f
                    a=Provenance274.ast.dump(Provenance274.ast.parse(z.read(f)));b=Provenance274.ast.dump(Provenance274.ast.parse(src.read_bytes()))
                    rows.append(dict(run=n,filename=f,archived_sha256=hashes[f],current_sha256=Provenance274.sha(src),
                             imported=f in seen,syntax_equal=a==b))
        Provenance274.save(Provenance274.OUT/'runtime_identity.csv',rows)
        return dict(archive_digest=Provenance274.PIN,source_files=7,archive_imports=len(rows),
                    syntax_changed=sorted({r['filename'] for r in rows if not r['syntax_equal']}))



if __name__=='__main__':print(json.dumps(Provenance274.run(),indent=2))
