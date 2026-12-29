"""Run against the real sealed workload when available."""
import os
from pathlib import Path
import pytest
from tail import Tail as ModuleEvidence


def test_empty_evidence_stays_unknown():
    assert ModuleEvidence().fraction(0,0) is None and ModuleEvidence().quantile([], .99) is None
    with pytest.raises(ValueError, match="partial native"):
        ModuleEvidence().audit_receipts({"window274":{"schema":1},"overflow":True}, page=1,capacity=8192,tile=128)


@pytest.fixture(scope="module")
def metrics():
    path = os.environ.get("MEMT_TAIL_ARCHIVE")
    if not path:
        pytest.skip("set MEMT_TAIL_ARCHIVE to the original recordings")
    return ModuleEvidence().evidence_evaluate(Path(path))


def test_extension_coverage(metrics):
    for r in metrics.values():
        c = r["native"]
        assert c["accepted"] + c["rejected"] == c["submitted"]
        assert c["matched_execution"] == c["accepted"]
        assert c["proposal_without_attempt"] == 0
    assert metrics["day"]["rates"]["corrected_mae_tokens"] is None


def test_workload_preview(metrics):
    for arm in ("A1","B1","B2","A2"):
        c = metrics[arm]["native"]
        assert c["quoted"] == c["corrected_exact"] == c["accepted"]
        assert c["corrected_abs_tokens"] < c["preview_abs_tokens"]


def test_terminal_and_publish(metrics):
    for r in metrics.values():
        t = r["terminal"]
        assert t["terminal_outputs"] == t["linked"] == t["confirmed"]
        assert r["lifecycle"]["published_ratio"] == 1
        assert r["lifecycle"]["slot_release_verified"] is None
