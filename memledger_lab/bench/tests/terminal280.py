"""Opt-in isolated G2 trial. No native state, allocator or reply is synthesized."""
import math
from route257 import Route257
key = Route257.key

NS=1_000_000
ARMS=('guard1_target','guard2_target','guard3_target','guard4_target')


class Terminal280:
    Route257 = Route257
    ARMS = ARMS
    NS = NS
    key = key
    math = math

    @staticmethod
    def calibration():
        from evidence277 import Evidence277
        FOLDER = Evidence277.FOLDER
        receipts = Evidence277.receipts
        MODES = Evidence277.MODES
        from real273 import Real273
        quant = Real273.quant
        require = Real273.require
        parts=[]
        for label in (MODES[0],MODES[3]):
            rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=receipts(FOLDER/'a/trial',label)
            values=[]
            for f in fs.values():
                i=outputs[f['native']][-1]
                if any(row[1]!='C' and not row[9] for row in z['window274']['batch'][i][-1]):continue
                overlap=False
                for j in range(i+1,len(bs)):
                    if bs[j][2]>=f['end']:break
                    if bs[j][8]:overlap=True;break
                if overlap:continue
                values.append((f['end']-bs[i][5])/Terminal280.NS)
            require(len(values)>=20,'insufficient quiet terminals')
            parts.append(dict(arm=label,n=len(values),p99=quant(values)))
        ms=Terminal280.math.ceil(max(x['p99'] for x in parts))
        require(ms==4,'recalibrate before another plan')
        return dict(source='joint277/a',samples=parts,cap_ms=ms,rule='ceil(max(per-arm quiet terminal P99))',
                    arms=['A','B','B','A'],actuator='prefill yield while awaiting matched fence and status',
                    active_decode_excluded=False,continuation_excluded=False,hard_bound=False,claim=False,
                    active_yield="one native decode per measured stage; never drop a continuation")



    @staticmethod
    def install(s,root,current,*,always=False):
        """ABBA switch and record sink only. The native scheduler owns every decision."""
        import json
        cfg=json.loads((root.parent/'g2_design.json').read_text())
        delivery=s.terminal_delivery
        assert delivery is not None and delivery.cap_ns==cfg['cap_ms']*Terminal280.NS
        assert s.ps.attn_tp_size==1 and not s.enable_overlap and s.vdq.params.objective=="tail"
        repair=cfg.get('intervention')=='execution_window'
        off=cfg.get('trial')=='pressure_retry' and not repair
        if off:
            assert always and cfg['handoff_all'] is False and cfg['terminal_all_off'] is True
        if cfg.get('trial')=='day_baseline':
            assert cfg['arms']==['A'] and not always and cfg['handoff_all'] is False
        else:
            assert cfg['arms']==['A','B','B','A']
        last=None
        delivery.enabled=False
        def observe(rid,item):
            nonlocal last
            state=current()
            if state is None:
                delivery.enabled=False
                return
            if last is not state:
                name=(root/'mode').read_text().strip()
                assert name in Terminal280.ARMS[:len(cfg['arms'])]
                delivery.enabled=cfg["terminal_guard"][Terminal280.ARMS.index(name)] if repair else not off and (always or name in Terminal280.ARMS[1:3])
                if repair:assert delivery.enabled==state['execution_window']['guard']==delivery.inline_retirement
                state['handoff280']=dict(native=True,treatment=delivery.enabled,cap_ms=cfg['cap_ms'],terminal=[])
                last=state
            item['uid']=Terminal280.key(rid)
            state['handoff280']['terminal'].append(item)
        delivery.observer=observe

