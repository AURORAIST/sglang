from joint248 import Joint, base, Path, csv, os
root=Path(os.environ['V'])
for arm,model,prev in [('control',base.Retained,'vdq247'),('joint',Joint,'vdq248')]:
    base.Retained=model
    with (root/(arm+'.cases')).open('x') as f,(root/(arm+'.windows')).open('x') as g,(root/(arm+'.receipts')).open('x') as h:
        Joint.writer,Joint.detail,Joint.receipts=map(csv.writer,(f,g,h))
        for scene in ('day','skew','return'):
            Joint.scene=scene
            base.run(root,Path(os.environ['PLAN'])/scene,arm)
            for suffix in ['.csv','.events','.actions']:
                path=Path(arm)/(scene+suffix)
                assert (root/path).read_bytes()==(root.parent/prev/path).read_bytes(),path
            print('MATCH',arm,scene,flush=True)
