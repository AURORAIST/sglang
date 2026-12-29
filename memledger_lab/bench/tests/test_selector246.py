from selector246 import Selector246
Option = Selector246.Option
choose = Selector246.choose

def test_preserve_peak_and_avoid_known_flip():
    a = Option("a",128,1,1,30000)
    b = Option("b",64,2,0,0)
    opts = {"a":a, "b":b}
    assert choose(["a"],opts,64) == ["b"]
    assert choose(["a"],opts,80) == ["a"]
    assert choose(["b"],opts,0) == ["b"]
    assert choose(["a"],{"a":a},0) == ["a"]
    assert choose(["a","b"],opts,0) == ["a","b"]
    assert choose(["a"],dict(opts,b=Option("b",64,2,0,30000)),0) == ["a"]
