"""Partition gap failures into observed physical opportunities. Never use future labels to route work."""
from constraints268 import Constraints268
bucket = Constraints268.bucket
quadrant = Constraints268.quadrant
records = Constraints268.records
severity = Constraints268.severity
study = Constraints268.study
from split267 import Split267
attach_rows = Split267.attach_rows
class Focus268:
    Constraints268 = Constraints268
    Split267 = Split267
    bucket = bucket
    quadrant = quadrant
    records = records
    severity = severity
    study = study
    attach_rows = attach_rows

    @staticmethod
    def interval(n):
        if type(n)!=int or n<=0:raise ValueError(n)
        if n<=128:return '1_128'
        if n<=192:return '129_192'
        if n<=256:return '193_256'
        if n<=384:return '257_384'
        return 'above384'

    @staticmethod
    def decompose(tags):
        result=[];counts=[];points=[];focus=[];cross=[];who=defaultdict(list)
        for tag in tags:
            d,o=loc(tag)
            for mode,arm in zip(MODES,ARMS):
                if not (d/(mode+'.warnings')).exists():continue
                z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'));qs=by(fetch(d/mode))
                axis,br=timelines(z);p={x['i']:dict(**x,tokens=br[x['i']]['tokens']) for x in z['profile']}
                source=defaultdict(list);block=defaultdict(set);isolated=[];all_affected=[];victims=defaultdict(set)
                for i,x in p.items():
                    if x['roles']=='Q':
                        for lane in x['lanes']:source[lane].append(i)
                owners={};lanes=defaultdict(list)
                for i,x in p.items():
                    for l,role in zip(x['lanes'],x['roles']):
                        if role=='Q':lanes[l].append(i)
                for lane,rs in group(qs.values(),lambda v:key(v['session'])).items():
                    for r,rid,own in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],lanes[lane],strict=True):
                        if p[own]['roles']=='Q':
                            assert valid_length(r)==p[own]['tokens']
                            owners[own]=r
                        h=ident(r);ts=c['times'][rid];labels=set();long=set();miss=[];f=tt(r);peak=max(r['gaps_ms'])
                        for start,end,gap in zip(ts[:-1],ts[1:],r['gaps_ms'],strict=True):
                            if gap<=55:continue
                            label,work,dec,rest=gap_label(axis,start,end,p,br)
                            _,ext,_,_=one(axis,start,end);hit=[i for i,n in ext.items() if n>=1000000]
                            i=hit[0] if len(hit)==1 else None
                            lab=Focus268.bucket(label,p.get(i));labels.add(lab)
                            if lab=='query_single_long':
                                long.add(i);victims[i].add(h)
                                assert i!=own
                                miss.append((i,gap,ext[i]/1e6,(end-start)/1e6-ext[i]/1e6))
                        if long:
                            all_affected.append(h)
                            for i in long:block[i].add(r['tenant'])
                        eligible=bool(long) and f<=120 and labels=={'query_single_long'}
                        worst=max((p[i]['tokens'] for i in long),default=0)
                        if eligible:isolated.append(h)
                        if long:
                            focus.append(dict(section=tag,arm=arm,id=h,tenant=r['tenant'],turn=r['turn'],f=f,g=peak,only_long=int(eligible),
                                  other='|'.join(sorted(labels-{'query_single_long'})),batches=len(long),max_tokens=worst,
                                  peak_excess=max(g-55 for i,g,e,x in miss),min_remaining=min(55-x for i,g,e,x in miss)))
                        who[h].append((tag,arm,r['tenant'],eligible,peak>55,f>120,r['prompt_sha256'],r['output_sha256'],worst))
                for i,rs in sorted(victims.items()):
                    r=owners[i];x=p[i]
                    assert x['tokens']>128 and x['gear']==0
                    points.append(dict(section=tag,arm=arm,i=i,owner=ident(r),tenant=r['tenant'],turn=r['turn'],tokens=x['tokens'],
                            live_range=Focus268.interval(x['tokens']),wall=br[i]['total_ms'],mem=x['mem_ns']/1e6,
                            affected=len(rs),affected_tenants=len(block[i]),other_tenants=len(block[i]-{r['tenant']}),
                            sole_path=len(set(isolated)&rs)))
                for bound in [192,256,384,None]:
                    rows=[r for r in focus if r['section']==tag and r['arm']==arm and r['only_long'] and (not bound or r['max_tokens']<=bound)]
                    result.append(dict(section=tag,arm=arm,max_length=bound or 'all',n=len(rows),tenants=len({r['tenant'] for r in rows})))
                batches=[x for x in points if x['section']==tag and x['arm']==arm]
                all_long=[x for x in p.values() if x['roles']=='Q' and x['tokens']>128]
                counts.append(dict(section=tag,arm=arm,all_long=len(all_long),intersect=len(batches),touched=len(all_affected),
                   cross_tenant=sum(x['other_tenants']>0 for x in batches),linked_to_sole=sum(x['sole_path']>0 for x in batches),sole_path=len(isolated),
                   lengths=len({x['tokens'] for x in batches}),median_wall=median(x['wall'] for x in batches)))
                print('focus',tag,arm,'all/hit/cross/touched/sole',len(all_long),len(batches),sum(x['other_tenants']>0 for x in batches),len(all_affected),len(isolated),'lengths',[x['n'] for x in result[-4:]])
        if not counts:return
        for h,vs in sorted(who.items()):
            assert len(vs)==len(counts)
            cross.append(dict(id=h,tenant=vs[0][2],trials=len(vs),only_long=sum(v[3] for v in vs),always_long_only=int(all(v[3] for v in vs)),
                            gap_every_run=int(all(v[4] for v in vs)),first_every_run=int(all(v[5] for v in vs)),
                            failed_every_run=int(all(v[4] or v[5] for v in vs)),same_content=int(len({v[6:8] for v in vs})==1),
                            max_tokens=max(v[8] for v in vs)))
        print('cross',len(counts),[(k,sum(x[k] for x in cross)) for k in ['always_long_only','gap_every_run','first_every_run','failed_every_run','same_content']])
        for n in ('always_long_only','gap_every_run','failed_every_run'):print('stable',n,sum(v[n] and v['same_content'] for v in cross))
        if list(tags)==['267','268'] and len(counts)==8:
            _,o=loc('268')
            for name,table in [('calls',points),('queries',focus),('windows',result),('summary',counts),('cross',cross)]:save(o/('long_'+name+'.csv'),table)

if __name__=='__main__':Focus268.decompose(sys.argv[1:])
