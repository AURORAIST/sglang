"""The MemT launch policy rejects unsupported configurations before workers start."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

validation = sys.modules["sglang.srt.memory.validation"]
startup = sys.modules["sglang.srt.memory.startup"]

RUNTIME = {
    "max_sessions_per_rank": 1,
    "max_inflight_commits_per_rank": 1,
    "min_kv_tokens": 1,
}


@pytest.fixture(autouse=True)
def native_boundaries(monkeypatch):
    """Feature/coalescing validators need the GPU runtime; they are not under test."""
    features = types.ModuleType("sglang.srt.memory.runtime.features")
    features.validate_graphs = lambda args: None
    features.validate_overlap = lambda args: None
    features.validate_query_chunks = lambda args: None
    features.enabled = lambda name: False
    features.overlap_phases = lambda: (False, False)
    features.sync_graph_config = lambda args: None
    monkeypatch.setitem(sys.modules, "sglang.srt.memory.runtime.features", features)
    coalescing = types.ModuleType("sglang.srt.memory.runtime.query_coalescing")
    coalescing.config_from_env = lambda: None
    monkeypatch.setitem(
        sys.modules, "sglang.srt.memory.runtime.query_coalescing", coalescing
    )
    graphs = types.ModuleType("sglang.srt.model_executor.cuda_graph_config")
    graphs.Backend = types.SimpleNamespace(
        FULL="full",
        BREAKABLE="breakable",
        TC_PIECEWISE="tc_piecewise",
        DISABLED="disabled",
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.model_executor.cuda_graph_config", graphs
    )


def server_args(**overrides):
    values = dict(
        disable_radix_cache=True,
        pp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        tokenizer_worker_num=1,
        nnodes=1,
        quantization=None,
        speculative_algorithm=None,
        disaggregation_mode="null",
        grpc_port=None,
        dtype="auto",
        load_format="auto",
        model_config_parser="auto",
        model_impl="auto",
        trust_remote_code=False,
        use_ray=False,
        encoder_only=False,
        language_only=False,
        is_embedding=False,
        smg_grpc_mode=False,
        grpc_mode=False,
        skip_tokenizer_init=False,
        enable_dp_lm_head=False,
        enable_return_hidden_states=False,
        enable_prefill_cp=False,
        enable_dsa_prefill_context_parallel=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        enable_torch_compile=False,
        enable_lora=False,
        enable_hierarchical_cache=False,
        enable_dp_attention=False,
        dp_size=1,
        ep_size=1,
        tp_size=1,
        kv_cache_dtype="auto",
        mamba_ssm_dtype="float32",
        enable_prefill_delayer=False,
        disable_overlap_schedule=False,
        chunked_prefill_size=8192,
        cuda_graph_config=None,
        max_prefill_tokens=16384,
        json_model_override_args="",
        model_path="/models/memt",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def check(args, model="memt-nano", **kwargs):
    validation.validate_server_args(
        args, model, chunk_tokens=8, runtime=RUNTIME, **kwargs
    )


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("pp_size", 2),
        ("attn_cp_size", 2),
        ("dcp_size", 2),
        ("nnodes", 2),
        ("tokenizer_worker_num", 2),
        ("quantization", "fp8"),
        ("speculative_algorithm", "EAGLE"),
        ("dtype", "float16"),
        ("load_format", "dummy"),
        ("model_config_parser", "custom"),
        ("model_impl", "custom"),
        ("max_prefill_tokens", 4),
    ],
)
def test_unsupported_topology_is_rejected(flag, value):
    with pytest.raises(ValueError, match=flag):
        check(server_args(**{flag: value}))


@pytest.mark.parametrize("flag", validation.DISALLOWED_SERVER_FLAGS)
def test_disallowed_flags_are_rejected(flag):
    with pytest.raises(ValueError, match=flag):
        check(server_args(**{flag: True}))


def test_config_merging_is_rejected():
    with pytest.raises(ValueError, match="--config merging"):
        check(server_args(), config_file="/tmp/merged.toml")


def test_nano_rejects_dp_attention():
    with pytest.raises(ValueError, match="enable_dp_attention"):
        check(server_args(enable_dp_attention=True))


def test_flash_requires_attention_tp1():
    with pytest.raises(ValueError, match="attention TP=1"):
        check(
            server_args(enable_dp_attention=True, tp_size=8, dp_size=4),
            model="memt-flash",
        )
    check(
        server_args(
            enable_dp_attention=True,
            tp_size=8,
            dp_size=8,
            kv_cache_dtype="fp8_e4m3",
        ),
        model="memt-flash",
    )


def test_flash_rejects_bf16_kv_cache():
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(
            server_args(
                enable_dp_attention=True,
                tp_size=8,
                dp_size=8,
                kv_cache_dtype="bfloat16",
            ),
            model="memt-flash",
        )


def test_pro_requires_dp1_and_fp32_mamba_state():
    with pytest.raises(ValueError, match="dp_size"):
        check(server_args(dp_size=2), model="memt-pro")
    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        check(server_args(mamba_ssm_dtype="bfloat16"), model="memt-pro")


def test_pro_mamba_dtypes_are_enforced_from_the_environment(monkeypatch):
    monkeypatch.setenv("SGLANG_MAMBA_CONV_DTYPE", "float32")
    with pytest.raises(ValueError, match="SGLANG_MAMBA_CONV_DTYPE"):
        check(server_args(), model="memt-pro")


def test_request_header_overrides_must_be_disabled(monkeypatch):
    monkeypatch.setenv("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", "1")
    with pytest.raises(ValueError, match="SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES"):
        check(server_args())


def test_overrides_may_only_touch_memt_runtime():
    with pytest.raises(ValueError, match="only memt_runtime"):
        check(
            server_args(
                json_model_override_args='{"memt": {"chunk_tokens": 4096}}'
            )
        )


def test_runtime_override_must_match_the_validated_capacity():
    with pytest.raises(ValueError, match="overrides differ"):
        check(
            server_args(
                json_model_override_args='{"memt_runtime": '
                '{"max_sessions_per_rank": 2, "max_inflight_commits_per_rank": 1, '
                '"min_kv_tokens": 1}}'
            )
        )


def test_memt_runtime_requires_the_exact_field_set():
    with pytest.raises(ValueError, match="Invalid memt_runtime fields"):
        validation.validate_runtime_config(
            {"memt_runtime": {"max_sessions_per_rank": 1, "chunk_tokens": 8}}, {}, {}
        )


def test_unsupported_memt_model_type_is_rejected():
    with pytest.raises(ValueError, match="Only MemT-1.0-Nano"):
        validation.validate_model_config({"model_type": "qwen3_moe", "memt": {}})


def test_ordinary_model_is_left_alone():
    args = SimpleNamespace(
        model_config=SimpleNamespace(hf_config={"hidden_size": 8}),
        json_model_override_args="",
    )
    assert startup.enforce_memory_startup(args) is False


def test_startup_gate_rejects_before_workers(monkeypatch):
    monkeypatch.setattr(
        validation,
        "validate_model_config",
        lambda config: ("memt-nano", SimpleNamespace(chunk_tokens=8)),
    )
    args = server_args(
        model_config=SimpleNamespace(
            hf_config={"memt_runtime": dict(RUNTIME)}
        ),
        json_model_override_args="",
    )
    assert startup.enforce_memory_startup(args) is True

    rejected = server_args(
        model_config=SimpleNamespace(
            hf_config={"memt_runtime": dict(RUNTIME)}
        ),
        json_model_override_args="",
        pp_size=2,
    )
    with pytest.raises(ValueError, match="pp_size"):
        startup.enforce_memory_startup(rejected)


def test_startup_gate_rejects_config_merging(monkeypatch):
    monkeypatch.setattr(
        validation,
        "validate_model_config",
        lambda config: ("memt-nano", SimpleNamespace(chunk_tokens=8)),
    )
    args = server_args(
        model_config=SimpleNamespace(hf_config={"memt_runtime": dict(RUNTIME)})
    )
    with pytest.raises(ValueError, match="--config merging"):
        startup.enforce_memory_startup(args, argv=["--config", "/tmp/merged.toml"])


def test_launcher_defaults_are_applied(monkeypatch):
    monkeypatch.setattr(
        validation,
        "validate_model_config",
        lambda config: ("memt-nano", SimpleNamespace(chunk_tokens=8)),
    )
    graph = SimpleNamespace(
        prefill=SimpleNamespace(backend="full"),
        decode=SimpleNamespace(backend="full"),
    )
    args = server_args(
        model_config=SimpleNamespace(hf_config={"memt_runtime": dict(RUNTIME)}),
        cuda_graph_config=graph,
    )
    assert startup.enforce_memory_startup(args, argv=[]) is True
    assert args.disable_overlap_schedule is True
    assert args.chunked_prefill_size == -1
    assert graph.prefill.backend == "disabled"
    assert graph.decode.backend == "disabled"


def test_explicit_graph_layout_is_not_overridden(monkeypatch):
    monkeypatch.setattr(
        validation,
        "validate_model_config",
        lambda config: ("memt-nano", SimpleNamespace(chunk_tokens=8)),
    )
    graph = SimpleNamespace(
        prefill=SimpleNamespace(backend="breakable"),
        decode=SimpleNamespace(backend="disabled"),
    )
    args = server_args(
        model_config=SimpleNamespace(hf_config={"memt_runtime": dict(RUNTIME)}),
        cuda_graph_config=graph,
    )
    startup.enforce_memory_startup(
        args, argv=["--cuda-graph-config", '{"prefill": {"backend": "breakable"}}']
    )
    assert graph.prefill.backend == "breakable"
    assert graph.decode.backend == "disabled"
