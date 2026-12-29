"""Pinned CPU recheck for trusted arrival ABBA and shared action accounting."""
from real273 import Real273
ROOT = Real273.ROOT
rd = Real273.rd
sha = Real273.sha
save = Real273.save
require = Real273.require
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
from audit281 import Audit281
trial = Audit281.run
from work282 import Work282
costs = Work282.run
from exposure282 import Exposure282
exposure = Exposure282.run
BASE=ROOT/'docs/research/272-spec-goals'


class Gate282:
    Audit281 = Audit281
    Evidence277 = Evidence277
    Exposure282 = Exposure282
    Real273 = Real273
    Work282 = Work282
    BASE = BASE
    FOLDER = FOLDER
    ROOT = ROOT
    costs = costs
    exposure = exposure
    rd = rd
    require = require
    save = save
    sha = sha
    trial = trial

    @staticmethod
    def verify(src):
        Gate282.require(set(src)=={'e'},'unexpected clock trial')
        files=src['e'];root=Gate282.FOLDER/'e'
        Gate282.require(len(files)==39 and {'clock281.json','trial/loaded.json','progress.jsonl','manifest.json'}<=files.keys(),'clock provenance')
        for name,digest in files.items():
            f=root/name
            Gate282.require(f.resolve().is_relative_to(root.resolve()) and not f.is_symlink() and Gate282.sha(f)==digest,'arrival record drift '+name)
        return files



    @staticmethod
    def run():
        pin=Gate282.BASE/'arrival_pins.json'
        source=Gate282.verify(Gate282.rd(pin))
        result,ab=Gate282.trial('e')
        Gate282.require(ab['sha256']==source and result['queries']==656 and not result['ready'] and
                ab['terminal_in_all_arms'] and not ab['authorized_for_promotion'],'arrival trial coverage')
        Gate282.require(all(x['n']==164 and x['official_callback_flip']==0 and x['new_arrival']==n
                for x,n in zip(result['clock'],[0,164,164,0],strict=True)),'clock drift')
        actions=Gate282.costs();probes=Gate282.exposure()
        from commitwait282 import Commitwait282
        waits = Commitwait282.run
        spans=waits('e')
        Gate282.require(len(spans['arms'])==4 and all(v['n']==64 and v['begin_attempts']==64+v['transaction_capacity']
                                            for v in spans['arms']),'begin transaction coverage')
        Gate282.require(len(actions)==len(probes)==8 and all(x['count_c']==64 and x['continued']==61 for x in actions),
                'commit timeline incomplete')
        Gate282.require(all(x['queries']==164 and x['hard_certificates']==0 for x in probes),'exposure not covered')
        info=dict(transaction_capacity=[v['transaction_capacity'] for v in spans['arms']],
                begin_wait_peaks=[v['peaked']['begin_wait'] for v in spans['arms']],queries=result['queries'],commit_transactions=sum(x['count_c'] for x in actions),
                strict=[x['passed'] for x in ab['arms']],late_but_local_ok=[x['late_but_local_ok'] for x in result['clock']],
                unexpired_earlier=sum(x['earlier_before_due'] for x in probes),
                expired_by_choice=sum(x['expired_by_selection'] for x in probes),
                healthy_at_dispatch=sum(x['with_healthy_decode'] for x in probes),
                prior_failures=sum(x['previous_client_failure'] for x in probes),
                live_exposures=sum(x['all_exposures'] for x in probes),
                lost=result['lost'],pinned=Gate282.sha(pin),claim=False,release=False)
        return info

