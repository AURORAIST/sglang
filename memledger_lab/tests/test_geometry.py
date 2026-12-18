from pathlib import Path

import pytest

from memledger_lab.calibration.geometry import (
    GIB,
    MIB,
    capacity_curve,
    from_config,
    human_bytes,
)

NANO = Path("/home/lxy/infra/1211/models/MemT-1.0-Nano")


def geometry(**kwargs):
    if not NANO.exists():
        pytest.skip("Nano checkpoint is not present on this node")
    return from_config(NANO, **kwargs)


def test_nano_state_matches_the_published_checkpoint():
    model = geometry()
    assert model.num_layers == 40
    assert len(model.memory_layers) == 10
    assert len(model.recurrent_layers) == 30
    # 10 layers x 16 heads x 256^2 x fp32 == 40 MiB, the report's session size.
    assert model.memory_bytes == 40 * MIB
    assert model.session_bytes > model.memory_bytes


def test_kv_per_token_follows_the_serving_dtype():
    bf16 = geometry()
    fp8 = geometry(kv_dtype="fp8_e4m3")
    assert bf16.kv_bytes_per_token == 20 * 1024
    assert fp8.kv_bytes_per_token == 10 * 1024
    assert bf16.kv_bytes(4096) == 80 * MIB


def test_tp_shards_state_and_kv():
    single = geometry()
    pair = geometry(tp=2)
    assert pair.memory_bytes == single.memory_bytes // 2
    assert pair.kv_bytes_per_token == single.kv_bytes_per_token // 2


def test_mamba_state_is_conv_plus_recurrent():
    model = geometry()
    assert model.mamba_bytes == model.conv_state_bytes + model.recurrent_state_bytes
    # bf16 recurrent state is 30 MiB; conv window adds ~1.4 MiB.
    assert 30 * MIB <= model.recurrent_state_bytes <= 31 * MIB


def test_capacity_curve_prices_an_explicit_slot_count():
    model = geometry()
    point = capacity_curve(model, hbm_gib=80.0, reserve_gib=20.0, sessions=8)
    assert point.sessions == 8
    free = 60 * GIB - 8 * model.session_bytes
    assert point.kv_tokens == free // model.kv_bytes_per_token


def test_capacity_curve_rejects_slots_that_do_not_fit():
    model = geometry()
    with pytest.raises(ValueError, match="lower the slot count"):
        capacity_curve(model, hbm_gib=0.1, reserve_gib=0.0, sessions=100)


def test_human_bytes_keeps_three_significant_digits():
    assert human_bytes(40 * MIB) == "40 MiB"
    assert human_bytes(1536) == "1.5 KiB"
