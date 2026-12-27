"""Verified one-card experiment. Both arms use one captured model, same allocations and chain."""
import subprocess as sp,os,sys,json,signal,time,hashlib,socket,fcntl
from controller262 import root,lab,b,get,verify,wait_free,start,ready,Path
from trace263 import MODES,CHECK,verify_states,Counter
prior=lab/'results/cover266/resident'
d=lab/'results/intent267'
port=31611
def wait(trial,label,ext):
    for i in range(150):
        if (trial/(label+ext)).is_file():return
        if i%10==0:get(port,'stats')
        time.sleep(.1)
    raise TimeoutError(label+ext)

def proof(trial,proc,rank):
    samples=[];qs=[]
    for label in CHECK:
        verify(trial,proc.pid,rank)
        assert not get(port,'stats')['sessions']
        (trial/'mode').write_text(label)
        wait(trial,label,'.started')
        target=trial/(label+'.fixture.json')
        print('start fixture',label,flush=True)
        sp.run([sys.executable,'-B',str(b/'probe266.py'),str(port),str(target)],check=True,timeout=240,stdin=sp.DEVNULL)
        assert not get(port,'stats')['sessions']
        time.sleep(.4)
        (trial/(label+'.snapshot')).touch()
        wait(trial,label,'.batch.json')
        z=json.loads((trial/(label+'.batch.json')).read_text())
        samples.append(z);qs.append(json.loads(target.read_text()))
        print('fixture',label,len(z['states']),Counter(p['roles'] for p in z['profile'] if p['gear']),flush=True)
    delta=verify_states(*samples)
    diffs=[i for i,(x,y) in enumerate(zip(*qs,strict=True)) if x!=y]
    assert len(qs[0])==211 and len(samples[0]['states'])==90
    ptr=lab/'results/scope263/trial/guard1_target/events.jsonl'
    src=[json.loads(l) for l in ptr.read_text().splitlines()]
    prior=Counter((r['payload_sha256'],r['published_version'],r['prefills']) for r in src if r['op']=='commit')
    for sample in qs:
        assert Counter((r['payload'],r['version'],r['segments']) for r in sample if r.get('payload'))==prior
    for p in samples[1]['profile']:
        if p['gear']:
            assert p['roles'] in ('Q','C') and p['gear']==samples[1]['batches'][p['i']][9]
            if p['roles']=='C':assert p['gear']==128
    assert not any(p['gear'] for p in samples[0]['profile'])
    hits=[p for p in samples[1]['profile'] if p['gear'] and p['roles']=='C']
    assert any(p['gear'] and p['roles']=='Q' for p in samples[1]['profile'])
    info=dict(state_differences=delta,output_differences=diffs,commit_hits=len(hits),checked=len(qs[0]))
    (trial/'proof.json').write_text(json.dumps(info));print('proof',info,flush=True)
    assert not delta and len(hits)>=350, 'insufficient identical write evidence'
    assert all(s[0]==10 and s[1]==41943040 for s in samples[1]['states'])
    assert not diffs, 'query check failed, measured workload forbidden'
    short=[p['gear'] for p in samples[1]['profile'] if p['roles']=='Q'][-121:]
    assert short==list(range(8,129)), 'missing exact query shape'
    (trial/'query.ok').touch()
    (trial/'write.ok').touch()
def run():
    cfg=json.loads((prior/'config.json').read_text())
    assert cfg['MEMT_PORT']=='31599' and cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
    prior_pid=int((prior/'pid').read_text()); prior_rank=int((prior/'rank0.ready').read_text())
    assert (prior_pid,prior_rank)==(1850751,1850800)
    assert 'restored memt-http-v1' in (prior.parent/'controller.log').read_text()
    assert all((prior.parent/'trial'/(m+'.warnings')).read_text()=='0' for m in MODES)
    assert (b/'observe267/sitecustomize.py').is_file()
    assert (d/'cpu.ok').exists()
    assert hashlib.sha256((lab/'results/pause256/plan/plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    trial=d/'trial';resident=d/'resident'
    assert not trial.exists() and not resident.exists()
    assert cfg['MEMT_MAX_INFLIGHT_COMMITS']=='2'
    verify(prior,prior_pid,prior_rank)
    assert not get(31599,'stats')['sessions']
    tcfg=dict(cfg,MEMT_PORT=str(port),MEMT_TRACE267=str(trial),PYTHONPATH=str(b/'observe267')+':'+str(b))
    tcfg.pop('MEMT_OBSERVE_256',None)
    tcfg.update(MEMT_PREFILL_GRAPH='1',MEMT_PREFILL_GRAPH_BS=' '.join(map(str,range(8,129))),MEMT_PREFILL_GRAPH_MAX='128',
                MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH='1',MEMT_GRAPH_STATS_INTERVAL='0')
    assert cfg['MEMT_MAX_INFLIGHT_COMMITS']=='2'
    verify(prior,prior_pid,prior_rank)
    assert not get(31599,'stats')['sessions']
    proc=None
    os.kill(prior_pid,signal.SIGTERM)
    print('stopping idle resident %s on 4' % prior_pid,flush=True)
    try:
        for _ in range(75):
            if not Path('/proc/%s'%prior_rank).exists() and not Path('/proc/%s'%prior_pid).exists():break
            time.sleep(.5)
        assert not Path('/proc/%s'%prior_rank).exists() and not Path('/proc/%s'%prior_pid).exists()
        wait_free()
        proc=start(trial,tcfg,'rank.ready')
        rank=ready(trial,proc,port,'rank.ready')
        assert int((trial/'batch.ready').read_text())==rank
        proof(trial,proc,rank)
        for label in MODES:
            verify(trial,proc.pid,rank)
            assert not get(port,'stats')['sessions']
            (trial/'mode').write_text(label)
            for _ in range(60):
                if (trial/(label+'.started')).exists():break
                if _%10==0:get(port,'stats')
                time.sleep(.1)
            assert (trial/(label+'.started')).exists()
            z=(trial/'server.log').stat().st_size
            print('begin',time.time(),label,flush=True)
            with (trial/(label+'.log')).open('x') as f:
                r=sp.run([sys.executable,'-B',str(b/'client267.py'),str(trial),label],stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,timeout=265)
            if r.returncode:raise RuntimeError(label+' failed')
            time.sleep(.5)
            with (trial/'server.log').open('rb') as f:
                f.seek(z);warnings=sum(b'but the state was deleted' in l for l in f)
            fen=json.loads((trial/(label+'.fences.json')).read_text())
            client=json.loads((trial/(label+'.client.json')).read_text())
            assert len(fen)==len(client['records'])==len(client['release'])==164
            assert all(v['trace'] is not None for v in fen.values())
            assert len(get(port,'stats')['sessions'])==0
            ret=json.loads((trial/(label+'.retire.json')).read_text())
            assert set(ret)==set(fen)==set(client['release'])==set(client['records'])
            assert all(v[3] and len(v[2])==1 and v[2][0][2] for v in ret.values())
            assert warnings==0
            rows=[json.loads(l) for l in (trial/label/'events.jsonl').read_text().splitlines()]
            assert len(rows)==228 and all(z['ok'] for z in rows)
            assert sum(z['op']=='commit' for z in rows)==64
            print('retire',label,'guard hits',sum(v[2][0][2][4] for v in ret.values()),'over80',sum((v[1]-v[0])>80e6 for v in ret.values()),flush=True)
            assert set(client['times'])==set(fen)
            assert all(len(client['times'][k])==r[2] and client['times'][k][-2:]==r[:2] for k,r in client['records'].items())
            (trial/(label+'.snapshot')).touch()
            for _ in range(120):
                if (trial/(label+'.batch.json')).exists():break
                # Wake inactive schedulers through the normal, read-only control path.
                if _%10==0:get(port,'stats')
                time.sleep(.1)
            z= json.loads((trial/(label+'.batch.json')).read_text())
            assert len(z['batches'])>100 and not z['overflow']
            assert len(z['tx'])==64 and set(z['tx'])==set(client['tx'])
            assert all(t['retired'] and t['publish'] and t['settle'] for t in z['tx'].values())
            assert all(len([t for t in p['owners'] if t])==p['roles'].count('C') for p in z['profile'])
            replayed=Counter(p['roles'] for p in z['profile'] if p['gear'])
            print('actual graph calls',replayed,'profile',len(z['profile']),'tx',len(z['tx']),flush=True)
            assert replayed['C']>200 and not (set(replayed)-{'C','Q'}) and replayed['Q']>0
            assert all(not p['gear'] or p['gear']==z['batches'][p['i']][9] for p in z['profile'])
            assert all(not p['gear'] or p['roles']!='C' or p['gear']==128 for p in z['profile'])
            extended=sum(65<=p['gear']<=127 for p in z['profile'])
            print('extended shapes replayed',extended,flush=True)
            assert extended>0
            notice=json.loads((trial/(label+'.notice.json')).read_text())
            assert len(notice['records'])==64 and set(notice['records'])==set(z['tx'])
            assert all(r['tokens']==z['tx'][i]['tokens'] for i,r in notice['records'].items())
            print('notice',Counter(r['cause'] for r in notice['records'].values()),len(notice['hints']),'waited',sum(bool(r['steps']) for r in notice['records'].values()),flush=True)
            assert len(notice['hints'])>=300
            assert all((x['cause']=='reference')==(label in (MODES[0],MODES[3])) for x in notice['records'].values())
            print('missing extension sizes',sum(not r[9] for r in z['batches'] if r[6]=='EXTEND'),flush=True)
            assert z['counters'].get('yield',0)==z['counters'].get('after_yield_DECODE',0)
            print('completed',time.time(),label,client['counts'],warnings,len(z['batches']),len(z['controls']),flush=True)
            (trial/(label+'.warnings')).write_text(str(warnings))
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=80)
        if Path('/proc/%s'%prior_pid).exists():raise RuntimeError('prior service still present')
        wait_free()
        newcfg=dict(cfg,MEMT_OBSERVE_256=str(resident))
        new=start(resident,newcfg,'rank0.ready')
        ready(resident,new,31599,'rank0.ready')
        print('restored',get(31599,'capabilities').get('protocol'),flush=True)
if __name__=='__main__':
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()