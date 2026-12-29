"""Trace the first output difference and subsequent inputs in joint290/a.
Reads only real archived receipts. No replay, generation or reconstruction of token IDs.
"""
import argparse, fcntl, json, os, tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from evidence290 import Evidence290 as src
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
records = Real273.records
rd = Real273.rd
sha = Real273.sha
save = Real273.save
require = Real273.require
halves = Real273.halves
from ledger265 import Ledger265
key = Ledger265.key
ident = Ledger265.ident
from runner import Runner
digest = Runner.digest
from workload import Workload
commit_inputs = Workload.commit_inputs
read_rows = Workload.read_rows

HERE=Path(__file__).resolve().parent
OUT=ROOT/'docs/research/292-output-lineage'
SPEC=src.SPEC
ARCHIVE=src.T
DATA=ROOT.parent/'dataset/mixed_trace_15k'
ROLES=('initial','post_commit','continuation')


class Lineage292:
    Ledger265 = Ledger265
    Real273 = Real273
    ARCHIVE = ARCHIVE
    Counter = Counter
    DATA = DATA
    HERE = HERE
    LAB = LAB
    OUT = OUT
    Path = Path
    ROLES = ROLES
    ROOT = ROOT
    Runner = Runner
    SPEC = SPEC
    Workload = Workload
    argparse = argparse
    combinations = combinations
    commit_inputs = commit_inputs
    defaultdict = defaultdict
    digest = digest
    fcntl = fcntl
    halves = halves
    ident = ident
    json = json
    key = key
    os = os
    rd = rd
    read_rows = read_rows
    records = records
    require = require
    save = save
    sha = sha
    src = src
    tempfile = tempfile

    @staticmethod
    def corpus(plan):
        wanted={s['source'] for s in plan}
        Lineage292.require(len(wanted)==len(plan)==40,'corpus mapping')
        found={}
        for row in Lineage292.read_rows(Lineage292.DATA/'corpus.jsonl'):
            uid=row['id']
            if uid in wanted:
                Lineage292.require(uid not in found,'duplicate source id')
                found[uid]=row
        Lineage292.require(found.keys()==wanted,'missing source session')
        return found



    @staticmethod
    def read_arm(mode,plan,material):
        rows,met,bs,profiles,heads,pieces,outputs,cmap,choice,c,fs,z=Lineage292.src.e.receipts(Lineage292.ARCHIVE,mode)
        by_session=Lineage292.defaultdict(list)
        for r in rows:by_session[r['session_key']].append(r)
        tx_by_lane=Lineage292.defaultdict(list)
        for tx,v in c['tx'].items():tx_by_lane[v['lane']].append(tx)
        tx_native={v:k for k,v in cmap.items()}
        Lineage292.require(len(tx_native)==len(cmap)==len(c['tx'])==64,'one transaction per native Commit')
        turns={};owner={};prior_commits={};counts=Lineage292.Counter();lanes=set();instances=set()
        for s in plan:
            sid=s['session_key'];seq=sorted(by_session[sid],key=lambda x:x['start_ms'])
            lane=Lineage292.key(seq[0]['session'])
            Lineage292.require(lane not in lanes and all(Lineage292.key(r['session'])==lane for r in seq),'session alias')
            lanes.add(lane)
            txs=sorted(tx_by_lane[lane],key=lambda t:c['tx'][t]['begin'][0])
            pubs=c['lanes'][lane]
            idx=version=offset=previous=0
            commits=[];instance=None
            for event,r in zip(s['events'],seq,strict=True):
                Lineage292.require((r['turn'],r['op'])==(event['turn'],event['op']) and r['source']==s['source'],'plan order')
                row=material[s['source']]
                if event['op']=='commit':
                    segments=Lineage292.commit_inputs(row,event)
                    payload=[n for v in segments for n in v]
                    tx=txs[version];h=tx_native[tx];actual=z['tx'][tx]
                    Lineage292.require(h not in owner and r['payload_sha256']==Lineage292.digest(payload) and
                        r['input_tokens']==len(payload)==actual['tokens'] and r['prefills']==len(segments)
                        and r['published_version']==version+1 and actual['lane']==lane,'Commit material or version')
                    Lineage292.require(previous<=c['tx'][tx]['begin'][0],'publish crossed previous operation')
                    previous=c['tx'][tx]['publish'][1]
                    version+=1;offset=0
                    owner[h]=('C',sid,version,r['payload_sha256'])
                    commits.append(h);counts['commit']+=1
                    continue
                pub=pubs[idx];finish=fs[pub];h=finish['native'];fid=Lineage292.ident(r)
                if instance is None:instance=finish['instance']
                Lineage292.require(finish['instance']==instance and finish['lane']==lane and finish['success'] and
                        h not in owner and fid not in turns,'query instance binding')
                ids=outputs[h];digests=tuple(c['tokens_digest'][pub]);times=c['times'][pub]
                Lineage292.require(len(digests)==len(ids)==r['output_tokens']==len(times) and
                        all(bs[i][4]<=u for u,i in zip(times,ids,strict=True)) and previous<=bs[ids[0]][2] and
                        finish['end']<=c['release'][pub][0]<=c['release'][pub][1]<=c['release'][pub][2] and
                        times[-1]<=c['release'][pub][0],'prior release / publication or output chain')
                previous=c['release'][pub][2]
                role='continuation' if offset else ('post_commit' if version else 'initial')
                seed=row['turns'][event['turn']]['prompt']
                if not offset:
                    Lineage292.require(r['prompt_sha256']==Lineage292.digest(seed) and r['input_tokens']==len(seed) and
                            r['cached_tokens']==0,'original input not restored')
                    counts['corpus_seeds']+=1
                else:
                    Lineage292.require(r['input_tokens']>len(seed),'missing session prefix')
                counts[role]+=1
                owner[h]=('Q',fid,r['prompt_sha256'],version)
                prior_commits[fid]=tuple(commits)
                turns[fid]=dict(sid=sid,version=version,offset=offset,role=role,h=h,prompt=r['prompt_sha256'],
                    output=r['output_sha256'],chain=digests,inputs=r['input_tokens'],cached=r['cached_tokens'],
                    passed=all(Lineage292.halves(r)),recovered=r['recovered'],paths=[],commits=(),token_count=len(ids))
                offset+=1;idx+=1
            Lineage292.require(idx==len(pubs) and version==len(txs) and instance and instance not in instances,'lane closure')
            instances.add(instance)
        Lineage292.require(lanes==set(c['lanes']) and len(turns)==164 and counts['commit']==64 and
                sum(x['passed'] for x in turns.values())==met['passed'],'arm conservation')
        # Signatures include every native member in order. No timestamps, request handles, or future tokens.
        commits=Lineage292.defaultdict(list)
        for i,entry,exit,seq,slot,members in z['window274']['batch']:
            b=bs[i];width=b[7];gear=profiles[i]['gear'] if b[8] else None
            Lineage292.require(width==len(members),'batch width')
            shape=[];peers=[]
            for h,k,prefix,a,end,full,limit,n0,n1,done in members:
                root=owner[h]
                Lineage292.require((root[0]=='C')==(k=='C'),'native owner')
                prior=None
                if k!='C':
                    x=turns[root[1]]
                    Lineage292.require(n0==len(x['paths']) and n1==n0+1 and outputs[h][n0]==i,'output index')
                    if k=='Q':
                        Lineage292.require(n0==0 and x['inputs']==full==end and prefix==a==x['cached'],'query prefix')
                    else:
                        Lineage292.require(k=='D' and n0>0,'non-native extension')
                        prior=x['chain'][n0-1]
                shape.append((k,prefix,a,end,full,limit,n0,None if k=='C' else x['inputs']))
                peers.append((root,prior))
            shape=(b[6],width,b[8],b[9],gear,tuple(shape));peers=tuple(peers)
            for pos,part in enumerate(members):
                h,k=part[:2]
                path=(width,pos,shape,peers)
                if k=='C':commits[h].append(path)
                else:turns[owner[h][1]]['paths'].append(path)
        Lineage292.require(set(commits)==set(cmap) and sum(len(x['paths']) for x in turns.values())==sum(map(len,outputs.values())),
                'missing batch path')
        for fid,x in turns.items():
            Lineage292.require(len(x['paths'])==x['token_count'],'token path conservation')
            x['commits']=tuple(tuple(commits[h]) for h in prior_commits[fid])
        return turns,dict(counts)



    @staticmethod
    def shape_cmp(x,y,n):
        a=x['paths'][:n];b=y['paths'][:n]
        Lineage292.require(len(a)==len(b)==n and n>0,'comparison span')
        same=lambda j:all(p[j]==q[j] for p,q in zip(a,b,strict=True))
        return dict(identical_width_trace=same(0),identical_position_trace=same(1),
            identical_prefill_shape=a[0][:3]==b[0][:3],
            identical_shape_trace=all(p[:3]==q[:3] for p,q in zip(a,b,strict=True)),
            identical_observed_path=a==b,identical_commit_paths=x['commits']==y['commits'],
            identical_cache=x['cached']==y['cached'],same_width_at_end=a[-1][0]==b[-1][0],
            same_peers_at_end=a[-1][3]==b[-1][3])




    @staticmethod
    def pair(left,right,label):
        Lineage292.require(left.keys()==right.keys(),'unpaired logical keys')
        flags=Lineage292.defaultdict(Lineage292.Counter);results=[];segments=set();keys_by_pair={};different_history=set();different_epoch=set()
        for fid,x in left.items():
            y=right[fid]
            Lineage292.require(all(x[k]==y[k] for k in ('sid','version','role','offset')),'logical turn mismatch')
            g=(x['sid'],x['version']);same=x['prompt']==y['prompt'];eq=x['output']==y['output']
            Lineage292.require((x['chain']==y['chain'])==eq and (not same or x['inputs']==y['inputs']),'digest contradiction')
            affected=g in segments
            if not same:
                Lineage292.require(affected and x['role']=='continuation','different input without a preceding difference')
            status='changed_input' if not same else 'stable' if eq else 'same_input_divergence'
            tokens=min(len(x['chain']),len(y['chain']))
            prefix=next((k for k,(a,b) in enumerate(zip(x['chain'],y['chain'])) if a!=b),tokens)
            is_diff=(status=='same_input_divergence')
            if is_diff:segments.add(g)
            # Equal-prefix chains with only a length difference have no shared divergent position.
            pos=prefix+1 if is_diff and prefix<tokens else 0
            tr=Lineage292.shape_cmp(x,y,pos or tokens)
            tr['same_recovery_flag']=x['recovered']==y['recovered']
            tr['same_prior_query_paths']=x['sid'] not in different_history
            tr['same_prior_epoch_paths']=g not in different_epoch
            row=dict(pair=label,turn_key=fid,role=x['role'],version=x['version'],ordinal=x['offset'],
                     category=status,prior_difference=int(affected),prefix_equal_tokens=prefix if same else None,
                     divergent_token=pos or None,output_equal=int(eq),length_only=int(is_diff and not pos),
                     passed_left=int(x['passed']),passed_right=int(y['passed']),
                     **{k:int(v) for k,v in tr.items()})
            results.append(row)
            for group in ('all',x['role']):
                v=flags[group];v['pairs']+=1;v[status]+=1;v['seen_prior']+=affected
                v['unchanged_after_prior']+=affected and same
                flip=x['passed']!=y['passed']
                v[status+'_flips']+=flip
                v['new_miss']+=x['passed'] and not y['passed'];v['recovered']+=not x['passed'] and y['passed']
                if is_diff:
                    v['starts_divergent_segment']+=not affected
                    v['length_only']+=not pos
                    if pos:
                        v['shared_divergent_position']+=1
                        v['first_token']+=pos==1
                        v['same_width_until_previous']+=all(p[0]==q[0] for p,q in zip(x['paths'][:prefix],y['paths'][:prefix],strict=True))
                        for k,b in tr.items():v[k]+=b
                        v['same_query_and_commit_paths']+=tr['identical_observed_path'] and tr['identical_commit_paths']
                        v['same_recorded_session_paths']+=tr['identical_observed_path'] and tr['identical_commit_paths'] and tr['same_prior_query_paths']
            if not (same and eq and x['paths']==y['paths']):
                different_history.add(x['sid']);different_epoch.add(g)
            keys_by_pair[fid]=status
        Lineage292.require(sum(flags['all'][k] for k in ('stable','changed_input','same_input_divergence'))==164 and
                flags['all']['starts_divergent_segment']==len(segments),'propagation accounting')
        return results,{k:dict(v) for k,v in flags.items()},keys_by_pair



    @staticmethod
    def analyze():
        _,identity=Lineage292.src.evidence()
        Lineage292.require(Lineage292.sha(Lineage292.src.OUT/'receipts.sha256.json')==Lineage292.rd(Lineage292.SPEC/'spec.json')['current_receipts']['pin_sha256'],
                'source pin mismatch')
        plan=Lineage292.records(Lineage292.ARCHIVE/Lineage292.src.REPEATS[0]/'plan.jsonl')
        material=Lineage292.corpus(plan)
        arms=[];counts=[];pairs=[];details=[];aggregate=Lineage292.defaultdict(Lineage292.Counter);per_turn=Lineage292.defaultdict(set)
        for m in Lineage292.src.REPEATS:
            a,c=Lineage292.read_arm(m,plan,material)
            arms.append(a);counts.append(c)
        # Cross-check legacy two-way comparisons but do not consume their classifications as features.
        prior=Lineage292.rd(Lineage292.src.OUT/'summary.json')
        prior_gate=Lineage292.rd(Lineage292.ROOT/'docs/research/291-window-correction/gate.json')
        Lineage292.require(Lineage292.sha(Lineage292.src.OUT/'summary.json')==prior_gate['check_files']['docs/research/290-current-code/summary.json']
                and prior_gate['performance_claim'] is False,'unverified repeat summary')
        for (i,j),orig in zip(Lineage292.combinations(range(4),2),prior['pairs'],strict=True):
            label=f'R{i+1}-R{j+1}'
            rows,f,ks=Lineage292.pair(arms[i],arms[j],label)
            allf=Lineage292.Counter(f['all'])
            Lineage292.require(label==orig['pair'] and allf['pairs']==orig['n'] and allf['stable']==orig['same_both'] and
                    allf['changed_input']==orig['n']-orig['same_input'] and
                    allf['same_input_divergence']==orig['same_input_output_diff'] and
                    allf['new_miss']==orig['new_miss'] and allf['recovered']==orig['recovered'] and
                    allf['stable_flips']==orig['strict_same_input_output_new_miss']+orig['strict_same_input_output_recovered']
                    and allf['shared_divergent_position']-allf['same_width_at_end']==orig['width_changed_at_first_difference'],
                    'pair result disagrees with receipt-level audit')
            for fid,category in ks.items():per_turn[fid].add(category)
            for k,x in f.items():aggregate[k].update(x)
            details.extend(rows);pairs.append(dict(pair=label,**allf))
        common=sum('changed_input' not in vals for vals in per_turn.values())
        stable=sum(vals=={'stable'} for vals in per_turn.values())
        Lineage292.require(all(a['sid']==b['sid'] for a,b in zip(arms[0].values(),arms[1].values(),strict=True)),'traversal')
        Lineage292.require(common==prior['paired_identical_prompt_all'] and stable==prior['paired_identical_io_all']
                and len(details)==984 and len(per_turn)==164 and all(c==counts[0] for c in counts),
                'logical turn denominator')
        uniq=Lineage292.Counter()
        for k,vals in per_turn.items():
            role=arms[0][k]['role']
            uniq[role+'_logical']+=1
            if 'same_input_divergence' in vals:uniq[role+'_any_same_input_divergence']+=1
            if 'changed_input' in vals:uniq[role+'_any_changed_input']+=1
            if vals=={'stable'}:uniq[role+'_always_stable']+=1
        Lineage292.require(sum(aggregate[k]['pairs'] for k in Lineage292.ROLES)==len(details),'role coverage')
        # Controls use the same logical turn, same input and output token index. Multiple controls
        # can exist and can share arms with cases. This is an association check, not an independent test.
        stable_pairs=Lineage292.defaultdict(list)
        for i,j in Lineage292.combinations(range(len(arms)),2):
            for fid,x in arms[i].items():
                y=arms[j][fid]
                if x['prompt']==y['prompt'] and x['output']==y['output']:
                    stable_pairs[fid,x['prompt']].append((x,y))
        matched=Lineage292.Counter()
        for row in details:
            if not row['divergent_token']:continue
            a=int(row['pair'][1])-1;fid=row['turn_key'];n=row['divergent_token']
            ctrls=[Lineage292.shape_cmp(x,y,n) for x,y in stable_pairs[fid,arms[a][fid]['prompt']] if len(x['chain'])>=n]
            if not ctrls:continue
            matched['divergent_pairs_with_control']+=1;matched['control_links']+=len(ctrls)
            for k in ('identical_width_trace','identical_shape_trace','identical_observed_path','same_width_at_end'):
                matched['changed_'+k]+=row[k]
                matched['stable_'+k]+=sum(1 for c in ctrls if c[k])
        fields=sorted(set().union(*(r.keys() for r in pairs))-{'pair'})
        pairs=[dict(pair=r['pair'],**{k:r.get(k,0) for k in fields}) for r in pairs]
        divergent=[r for r in details if r['divergent_token'] is not None]
        positions=sorted(r['divergent_token'] for r in divergent)
        observed_pos=dict(n=len(positions),minimum=min(positions,default=None),maximum=max(positions,default=None),
                p50_nearest_rank=positions[(len(positions)-1)//2] if positions else None,first_eight=sum(v<=8 for v in positions))
        changes={k:dict(new_miss=sum(r['passed_left']>r['passed_right'] for r in details if r['category']==k),
                        recovered=sum(r['passed_left']<r['passed_right'] for r in details if r['category']==k))
                  for k in ('stable','changed_input','same_input_divergence')}
        manifest=Lineage292.rd(Lineage292.src.H/'manifest.json')['sources']
        sources={str(p.relative_to(Lineage292.ROOT)):dict(sha256=Lineage292.sha(p),recorded_before_trial=str(p.relative_to(Lineage292.ROOT)) in manifest)
                 for p in [Lineage292.HERE/'lineage292.py',Lineage292.HERE/'evidence290.py',Lineage292.HERE/'evidence277.py',Lineage292.HERE/'client277.py',
                         *(Lineage292.LAB/'bench/python'/n for n in ('runner.py','workload.py','client.py'))]}
        result=dict(schema='lineage292.v1',corpus_sha256=Lineage292.src.e.CORPUS,plan_sha256=Lineage292.src.e.PLAN,
                  receipts_sha256=identity['raw_pin_sha256'],sources=sources,per_run=counts,
                  verified_seed_prompts=sum(u['corpus_seeds'] for u in counts),
                  verified_commit_payloads=sum(u['commit'] for u in counts),
                  logical=dict(n=164,same_input=common,same_input_and_output=stable,**uniq),
                  first_difference=observed_pos,change_categories=changes,roles={k:dict(v) for k,v in aggregate.items()},pairs=pairs,matched_paths=dict(matched),
                  request_pair_unit='same logical turn, two of four repetitions, not independent',
                  earlier_difference_is_causal_proof=False,native_mem_content_attested=False,
                  full_day=False,performance_claim=False,policy_change=False,
                  output_identity_passed=stable==len(per_turn))
        return result,details



    @staticmethod
    def run(out=OUT):
        Lineage292.require(__debug__ and Lineage292.os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only checked audit')
        doc,rows=Lineage292.analyze()
        if out is not None:
            out.mkdir(parents=True,exist_ok=True)
            with Lineage292.tempfile.TemporaryDirectory(dir=out,prefix='audit-') as tmp:
                base=Lineage292.Path(tmp)
                for name,items in [('comparisons.csv',rows),('pairs.csv',doc['pairs'])]:
                    Lineage292.save(base/name,items)
                doc['tables']={name:Lineage292.sha(base/name) for name in ('comparisons.csv','pairs.csv')}
                Lineage292.save(base/'summary.json',doc)
                for name in ['comparisons.csv','pairs.csv','summary.json']:Lineage292.os.replace(base/name,out/name)
        return doc



    @staticmethod
    def main():
        p=Lineage292.argparse.ArgumentParser(description=__doc__)
        p.add_argument('--strict',action='store_true')
        a=p.parse_args()
        Lineage292.os.environ['CUDA_VISIBLE_DEVICES']=''
        from windows273 import Windows273
        CACHE = Windows273.CACHE
        CACHE.mkdir(exist_ok=True,parents=True)
        with (CACHE/'audit.lock').open('a') as lock:
            Lineage292.fcntl.flock(lock,Lineage292.fcntl.LOCK_EX|Lineage292.fcntl.LOCK_NB)
            doc=Lineage292.run()
        print(Lineage292.json.dumps(dict(logical=doc['logical'],roles=doc['roles']['all'],
                              output_identity_passed=doc['output_identity_passed']),ensure_ascii=False))
        return 2 if a.strict and not doc['output_identity_passed'] else 0



if __name__=='__main__':raise SystemExit(Lineage292.main())
