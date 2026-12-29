from joint248 import Joint248
window = Joint248.window

def test_prior_24_round_case():
    assert window(.12001,.01201,.120,2048,512,1,False)=='gap'
    assert window(.10001,.01201,.120,2048,512,1,False)=='fit'

def test_missing_cost_and_peak_are_not_credit():
    assert window(None,.01201,.120,2048,512,1,False)=='unknown'
    for free,slots,blocked in [(511,1,False),(512,0,False),(512,1,True)]:
        assert window(.01,.01201,.120,free,512,slots,blocked)=='capacity'

def test_gap_boundary():
    assert window(.10799,.01201,.120,512,512,1,False)=='fit'
    assert window(.108,.01201,.120,512,512,1,False)=='gap'
