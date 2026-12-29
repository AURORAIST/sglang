from pathlib import Path
from fractions import Fraction
import pytest
from tail import PhaseAudit as OpportunityLedger


def test_dedup_and_zero_progress():
    ledger = OpportunityLedger()
    evidence = dict(run="r", domain="w", batch_id=1, eligible=["A","B","B"],
                    progressed=["A","A"], verified=True)
    assert not ledger.settle(**evidence, extension=False)
    assert ledger.settle(**evidence)
    assert not ledger.settle(**evidence)
    assert ledger.debt("B") == Fraction(1,2) == -ledger.debt("A")
    assert ledger.summary()["jain"] == Fraction(1,2)
    assert ledger.summary()["worst"] == 0
    with pytest.raises(ValueError):
        ledger.settle(**dict(evidence, progressed=["B"]))


def test_zero_reference_and_unknown():
    ledger = OpportunityLedger()
    event = dict(run="r",domain="w",batch_id=2,eligible=["A","B"],progressed=[])
    assert not ledger.settle(**event,verified=None)
    assert ledger.summary()["unknown"] == 1
    assert ledger.settle(**event,verified=True)
    assert ledger.summary()["unknown"] == 0
    assert ledger.summary()["jain"] is None


def test_sealed_archive_is_not_proof_of_feasibility():
    path = Path(__file__).resolve().parents[2] / "docs/research/tail/resource-design/evidence/opportunities.csv"
    out = OpportunityLedger().historical_diagnostics(path)
    assert out["by_run"] == {"dayrepair1":148, "handoff1":61}
    assert (out["single_position"], out["visible_tenants"], out["visible_zero"]) == (33,26,5)
    assert out["strict"]["unknown"] == 209
    assert out["strict"]["batches"] == 0 and out["strict"]["jain"] is None
