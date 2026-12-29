"""Real archived receipt checks for the offline grouping audit."""
from pathlib import Path

import pytest
from tail import PhaseAudit
from tail import HOME, ExecutionWindow


def test_analysis_reads_main_overlay():
    import tail as module_evidence
    assert Path(module_evidence.__file__).resolve().parent == HOME / "memledger_lab"
    assert Path(ExecutionWindow.bound.__code__.co_filename).resolve() == (
        HOME / "overlay/python/sglang/srt/memory/scheduler/execution_window.py")
    assert ExecutionWindow.bound.__module__ == "execution_window"


@pytest.mark.parametrize("label", ["guard1_target","guard2_target","guard3_target","guard4_target"])
def test_sealed_work_is_counted_once(label):
    path = HOME / "memledger_lab/results/tail/handoff1/trial"
    if not (path/(label+".batch.json")).is_file():
        pytest.skip("sealed handoff1 archive not installed")
    result = PhaseAudit().shape_audit(path, label)
    c = result["counts"]
    assert c["train"]+c["cross"]+c["test"]+c["non_singleton"] == result["quoted_extend"]
    assert sum(v["test"] for v in result["comparison"].values()) == c["test"]
    for role, group in result["comparison"].items():
        assert c[role+"_single"] == c[role+"_preview_exact"]
        assert c[role+"_preview_mismatch"] == 0
        assert all(m["n"] == group["test"] for m in group["metrics"].values())


def test_no_fabricated_zero_work():
    with pytest.raises(ValueError):
        PhaseAudit().shape_key("Q",0)
