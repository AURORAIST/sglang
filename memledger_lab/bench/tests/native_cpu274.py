"""Check the real native Req interface on archived cold first turns. CPU only, no simulated execution."""
from array import array
from collections import Counter
from pathlib import Path
import json,sys,os,inspect,csv
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
require = Real273.require
rd = Real273.rd
sha = Real273.sha
save = Real273.save
from continuation274 import Continuation274
OUT = Continuation274.OUT
from ledger265 import Ledger265
by = Ledger265.by
fetch = Ledger265.fetch
ident = Ledger265.ident
loc = Ledger265.loc
MODES = Ledger265.MODES
from fair265 import Fair265
ARMS = Fair265.ARMS
from native274 import Native274
strict_limit = Native274.strict_limit
verify_native = Native274.verify_native
snapshot = Native274.snapshot


class NativeCpu274:
    Continuation274 = Continuation274
    Fair265 = Fair265
    Ledger265 = Ledger265
    Native274 = Native274
    Real273 = Real273
    ARMS = ARMS
    Counter = Counter
    LAB = LAB
    MODES = MODES
    OUT = OUT
    Path = Path
    ROOT = ROOT
    array = array
    by = by
    csv = csv
    fetch = fetch
    ident = ident
    inspect = inspect
    json = json
    loc = loc
    os = os
    rd = rd
    require = require
    save = save
    sha = sha
    snapshot = snapshot
    strict_limit = strict_limit
    sys = sys
    verify_native = verify_native

    @staticmethod
    def run():
        NativeCpu274.require(NativeCpu274.os.environ.get('CUDA_VISIBLE_DEVICES')=='','only run with visible devices disabled')
        from runner import Runner
        digest = Runner.digest
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.managers.schedule_policy import effective_chunk_limit
        hashes={}
        for unit in (Req,effective_chunk_limit):
            p=NativeCpu274.Path(NativeCpu274.inspect.getfile(unit)).resolve()
            rel=p.relative_to(NativeCpu274.ROOT.parent/'sglang-0.5.16/python')
            NativeCpu274.require(NativeCpu274.sha(p)==NativeCpu274.sha(NativeCpu274.ROOT/'overlay/python'/rel),'different native source')
            hashes[str(rel)]=NativeCpu274.sha(p)
        d,o=NativeCpu274.loc('268');old=NativeCpu274.LAB/'results/chunk271e/trial'
        start=NativeCpu274.rd(d/'config.json');oldcfg=NativeCpu274.rd(old/'config.json')
        NativeCpu274.require(start.get('CHUNKED_PREFILL_SIZE','-1')=='-1' and start.get('MEMT_PREFILL_TILE')=='128','baseline config')
        # The completed 271 arm establishes a supported chunk multiple of 64. This is
        # not an estimate of physical page size or proof of native allocation.
        size=int(oldcfg['CHUNKED_PREFILL_SIZE']);NativeCpu274.require(size==64,'historical chunk scope')
        with (NativeCpu274.OUT/'request_pieces.csv').open() as f:
            parts={(r['section'],r['arm'],r['id']):r for r in NativeCpu274.csv.DictReader(f)}
        source_ids={r['source'] for r in NativeCpu274.by(NativeCpu274.fetch(d/NativeCpu274.MODES[0])).values() if r['turn']==0}
        corpus={}
        with (NativeCpu274.ROOT.parent/'dataset/mixed_trace_15k/corpus.jsonl').open() as f:
            for line in f:
                row=NativeCpu274.json.loads(line)
                if row['id'] in source_ids:corpus[row['id']]=row
                if len(corpus)==len(source_ids):break
        NativeCpu274.require(len(corpus)==len(source_ids)==40,'real first turns')
        count=NativeCpu274.Counter();samples=set()
        for section,folder in (('268',d),('271',old)):
            for a,m in zip(NativeCpu274.ARMS,NativeCpu274.MODES,strict=True):
                try:NativeCpu274.verify_native(NativeCpu274.rd(folder/(m+'.batch.json')))
                except ValueError as e:
                    NativeCpu274.require('missing or incomplete' in str(e),'unexpected verification failure');count['rejected_without_receipts']+=1
                else:raise ValueError('aggregate archive promoted as native recovery proof')
                limit=NativeCpu274.rd(folder/m/'run.json')['parameters']['output_tokens']
                for r in NativeCpu274.by(NativeCpu274.fetch(folder/m)).values():
                    if r['turn']!=0:continue
                    ids=corpus[r['source']]['turns'][r['turn']]['prompt']
                    NativeCpu274.require(digest(ids)==r['prompt_sha256'] and len(ids)==r['input_tokens'],'prompt mismatch')
                    if r['cached_tokens']!=0:count['cached_omitted']+=1;continue
                    k=NativeCpu274.ident(r);info=parts[section,a,k]
                    req=Req(rid=k,origin_input_text=None,origin_input_ids=NativeCpu274.array('q',ids),
                            sampling_params=SamplingParams(temperature=0,max_new_tokens=limit,ignore_eos=False),
                            stream=True,chunk_tokens_limit=None)
                    req._refresh_fill_ids()
                    NativeCpu274.require(len(req.prefix_indices)==0 and effective_chunk_limit(None,req) is None,'initial state')
                    if section=='268':
                        active=int(info['first_active'])>0;busy=int(info['observed_tx_continuing'])>0
                        result=NativeCpu274.strict_limit(req,role='Q',candidate=size,alignment=size,active_decode=active,
                                            slot_busy=busy,global_limit=None)
                        NativeCpu274.require(result==effective_chunk_limit(None,req),'native request bound')
                        NativeCpu274.require((result is not None)==(active and not busy and len(ids)>size),'incorrect proposal')
                        if result is not None:
                            count['request_limit_readback']+=1;samples.add(k)
                            NativeCpu274.require(NativeCpu274.strict_limit(req,role='Q',candidate=size,alignment=size,active_decode=active,
                                                 slot_busy=busy,global_limit=None) is None,'overwrote an existing bound')
                        else:count['left_unlimited']+=1
                    else:
                        lengths=list(map(int,info['inferred_lengths'].split('|')))
                        NativeCpu274.require(sum(lengths)==len(ids) and min(lengths)>0 and max(lengths)<=size,'historical lengths')
                        at=0
                        for n in lengths:
                            req.set_extend_range(at,at+n)
                            obs=NativeCpu274.snapshot(req,'Q')
                            NativeCpu274.require(obs[3:6]==[at,at+n,len(ids)],'native range contract')
                            at+=n;count['range_readback']+=1
                        count['range_requests']+=1
                    count['cold_first_turns']+=1
        NativeCpu274.require(count['cold_first_turns']+count['cached_omitted']==320 and count['request_limit_readback']>0 and
                count['rejected_without_receipts']==8,'interface coverage')
        record=dict(**count,distinct_limit_inputs=len(samples),source=hashes,accepted_gpu_slices=0,
                    scope='native Req readback only, archived alignment quantum 64, no page-size or allocator claim',
                    native_dispatch_verified=False,recovery_verified=False)
        NativeCpu274.save(NativeCpu274.OUT/'native_cpu.json',record)
        return record


if __name__=='__main__':print(json.dumps(NativeCpu274.run(),indent=2))
