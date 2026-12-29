from admission247 import Admission247
gate = Admission247.gate
release_window = Admission247.release_window

def test_no_release_credit_without_active_decode():
    assert not release_window([], .03001, .12001)
    assert not release_window([0], .03001, .12001)

def test_shared_decode_is_a_time_bound_not_capacity():
    assert release_window([2,40], .03001, .12001)
    assert not release_window([8,40], .03001, .12001)
    assert release_window([7], .03001, .12001)

def test_immediate_pair_requires_all_checks():
    assert gate(True,False,True,True,True,True)=='ready'
    assert gate(True,False,True,True,False,True)=='peak'
    assert gate(False,False,True,True,True,True)=='not_head'
    assert gate(True,True,True,True,True,True)=='other_reclaim'
    assert gate(True,False,False,True,True,True)=='decode'
    assert gate(True,False,True,False,True,True)=='placement'
    assert gate(True,False,True,True,True,False)=='deadline'
