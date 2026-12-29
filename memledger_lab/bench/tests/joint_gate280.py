"""Read-only pinned replay audit. Does not import or launch any GPU controller."""
from real273 import Real273
sha = Real273.sha
rd = Real273.rd
require = Real273.require
ROOT = Real273.ROOT
LAB = Real273.LAB
save = Real273.save
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
A = Evidence277.OUT
from window278 import Window278
windows = Window278.run
B = Window278.DETAIL
from boundary279 import Boundary279
boundaries = Boundary279.run
from trial280 import Trial280
paired = Trial280.check
SPEC=ROOT/'docs/research/272-spec-goals'


class JointGate280:
    Boundary279 = Boundary279
    Evidence277 = Evidence277
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    A = A
    B = B
    FOLDER = FOLDER
    LAB = LAB
    ROOT = ROOT
    SPEC = SPEC
    boundaries = boundaries
    paired = paired
    rd = rd
    require = require
    save = save
    sha = sha
    windows = windows

    @staticmethod
    def verify(pins):
        maps=pins['files']
        JointGate280.require(set(maps)=={'a','b','c'},'native study set')
        for run,files in maps.items():
            root=JointGate280.FOLDER/run
            JointGate280.require(len(files)>15 and {'trial/loaded.json','trial/config.json','trial/server.log','progress.jsonl'}<=files.keys(),'pins incomplete')
            for name,value in files.items():
                path=root/name
                JointGate280.require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink() and
                        value==JointGate280.sha(path),'raw observation changed '+run+'/'+name)
        return maps



    @staticmethod
    def run():
        pins=JointGate280.rd(JointGate280.SPEC/'joint_pins.json')
        maps=JointGate280.verify(pins)
        n=[JointGate280.windows(tag) for tag in ('a','b')]
        arms=[]
        for tag,out in [('a',JointGate280.A),('b',JointGate280.B)]:
            r=JointGate280.rd(out/'summary.json')
            JointGate280.require(r['source_sha256']==maps[tag] and not r['benefit_claim'],'different baseline set')
            arms+=r['arms']
        JointGate280.require([v['options'] for v in n]==[11708,12508] and all(v['hard_certificates']==0 for v in n),'options')
        JointGate280.require(len(arms)==4 and all(v['passed']==48 and v['first_heads']==228 and v['query_steps']==0 and
                v['commits']==64 and v['queries']==164 for v in arms),'control coverage')
        JointGate280.require([v['warnings_C'] for v in arms]==[64,64,0,0] and not any(v['warnings_Q'] for v in arms),'warning drift')
        b=JointGate280.boundaries();tot=b['totals']
        JointGate280.require(tot['membership']['all_searches']==9597 and tot['membership']['finished_entries']==568
                and tot['admission']['conflicts']==tot['admission']['rejected']==165 and
                tot['admission'].get('admitted_conflicts',0)==0 and tot['admission']['accepted_while_slot_busy']==68
                and b['only_final']==130 and b['n']==160,'resource boundary')
        c=JointGate280.paired('c')
        JointGate280.require(c['sha256']==maps['c'] and not c['authorized_for_promotion'] and c['calibration']['cap_ms']==4,'trial protocol')
        JointGate280.require(all(not v['query_steps'] and v['first_heads']==228 and v['queries']==164 and v['commits']==64 for v in c['arms']),'paired coverage')
        JointGate280.require([v['protected']>0 for v in c['arms']]==[False,True,True,False],'incorrect arms')
        from residual280 import Residual280
        residual = Residual280.run
        from mixture280 import Mixture280
        mixture = Mixture280.run
        rem=residual('c');reg=mixture('c')
        JointGate280.require(len(reg)==sum(x['new_miss'] for x in c['pairs'][2:]) and rem['repeat_failed']==c['pairs'][1]['both_failed'],
                'unpaired regressions')
        from clock280 import Clock280
        clocks = Clock280.run
        observations=clocks()
        treated=[r for r in observations if r['group']=='c' and r['arm'] in ('B1','B2')]
        JointGate280.require(len(treated)==2 and sum(r['queries'] for r in treated)==80 and
                all(r['queries']==r['expired']+r['fresh_zero']+r['fresh_positive_loss'] for r in treated),'clock partition')
        return dict(continuing_batch_clocks=treated,regression_paths=reg,repeat_failures=rem['repeat_failed'],remaining_zero_same=rem['same_zero_tenants'],pins=JointGate280.sha(JointGate280.SPEC/'joint_pins.json'),archive_query_rounds=sum(x['queries'] for x in arms),
              reference_searches=tot['membership']['all_searches'],reference_options=sum(x['options'] for x in n),
              ghost_entries=tot['membership']['finished_entries'],slot_conflicts=tot['admission']['conflicts'],
              only_final=b['only_final'],abba_pass=[v['passed'] for v in c['arms']],paired_deltas=c['ordered_deltas'],
              paired_results=c['pairs'],hard_certificates=0,online_deploy=False)

