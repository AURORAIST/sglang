"""Opt-in graph and slot readers; metadata caching is enabled by default."""

import os
from dataclasses import replace
from importlib import import_module


# Runtime-overridable experiment switches.  These start from the environment at
# process boot and can be changed via POST /memt/config without restarting the
# server, so a single service can run several arms back-to-back.  Only switches
# whose value is read on the request hot path (admission / slicing) belong
# here; anything consumed once at startup (GC freeze, CUDA graph capture)
# stays env-only and must still restart.
_runtime_config: dict[str, int] = {}



class Features:
    @staticmethod
    def runtime_config() -> dict[str, int]:
        """Live experiment knobs, mutable via POST /memt/config."""
        return _runtime_config

    @staticmethod
    def set_runtime(key: str, value: int) -> None:
        _runtime_config[key] = int(value)

    @staticmethod
    def get_runtime(key: str, default: int) -> int:
        return _runtime_config.get(key, default)

    @staticmethod
    def enabled(name, *, environment=None):
        environment = os.environ if environment is None else environment
        # Runtime override wins for switches we registered as hot-pluggable.
        runtime_value = _runtime_config.get("enabled:" + name)
        if runtime_value is not None:
            return bool(runtime_value)
        value = environment.get(
            "MEMT_EXPERIMENT_" + name, "1" if name == "METADATA_CACHE" else "0"
        )
        if value not in ("0", "1"):
            raise ValueError(f"MEMT_EXPERIMENT_{name} must be 0 or 1")
        return value == "1"

    @staticmethod
    def freeze_gc_after_warmup(*, environment=None):
        """Freeze warmup-time garbage so scheduler GC cannot stall decoding later."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_FREEZE_GC", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_FREEZE_GC must be 0 or 1")
        return value == "1"

    @staticmethod
    def commit_chunk_policy(*, environment=None):
        """Reject requests for an extension that this core package does not install."""
        environment = os.environ if environment is None else environment
        policy = environment.get("MEMT_EXPERIMENT_COMMIT_CHUNK_POLICY", "atomic")
        if policy != "atomic":
            raise ValueError(
                "Continuous commit scheduling is provided by the separate global/tail extension"
            )
        return policy

    @staticmethod
    def candidate_slots_per_transaction():
        """The atomic writer uses one private transaction candidate."""
        return 1

    @staticmethod
    def commit_continuation(*, environment=None):
        """A commit segment continues the native state the previous one ended with.

        Every segment of a payload is a native request of its own, so without this the
        native KV rows and the recurrent (mamba) state of a segment are released when
        it finishes, and the next segment prefills from zero: the layer-0 state diverges
        from an uninterrupted prefill. Retaining the finished segment's native state in
        a commit slot lets the next segment extend it as an ordinary prefix.
        """
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_COMMIT_CONTINUATION", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_COMMIT_CONTINUATION must be 0 or 1")
        return value == "1"

    @staticmethod
    def continuation_shrink(*, environment=None):
        """Allow the preparation lease to shorten a commit continuation safely.

        The shortening guard is policy, not a scheduling objective: it only
        preserves commit pass count and refuses mixed read/write batches.
        """
        runtime = _runtime_config.get("continuation_shrink")
        if runtime is not None:
            return bool(runtime)
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_CONTINUATION_SHRINK", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_CONTINUATION_SHRINK must be 0 or 1")
        return value == "1"

    @staticmethod
    def chunk_actions(*, environment=None):
        """Choose query_first/co_batch/commit_chunk at commit chunk boundaries."""
        runtime = _runtime_config.get("chunk_actions")
        if runtime is not None:
            return bool(runtime)
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_CHUNK_ACTIONS", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_CHUNK_ACTIONS must be 0 or 1")
        return value == "1"

    @staticmethod
    def commit_merge(*, environment=None):
        """A commit transaction writes its whole payload in one publish-time forward.

        A segmented commit equals one uninterrupted prefill only if the segments are
        stitched back together. Buffering the payload and running it once at publish
        removes the stitching itself: 64+32 and a single 96 are the same forward, so
        the equality no longer depends on state carried across segments.
        """
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_COMMIT_MERGE", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_COMMIT_MERGE must be 0 or 1")
        return value == "1"

    @staticmethod
    def commit_read_pinned(*, environment=None):
        """Commit reads come from the state the transaction started with.

        A single-pass commit reads every token against the pre-commit state and
        only advances the write state. When a commit is delivered in several
        segments, reading each segment against the previous segment's write state
        changes the reads themselves, so the same payload produces different
        memory content and different logprobs. Pinning reads to the published slot
        keeps every segment on the single-pass semantics; the published slot is
        immutable until publish, so no extra state buffer is needed.
        """
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_COMMIT_READ_PINNED", "1")
        if value not in ("0", "1"):
            raise ValueError("MEMT_COMMIT_READ_PINNED must be 0 or 1")
        return value == "1"

    @staticmethod
    def restore_concurrency_limit(*, environment=None) -> int:
        """Concurrent host->GPU restore attempts permitted per rank (0 disables).

        Capacity refusals wait in the bounded service-side admission queue by
        default so a request is not dropped with 429 while another request releases
        capacity.  ``0`` restores the historical immediate-refusal path.
        """
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_RESTORE_CONCURRENCY", "1").strip()
        if not value.isdecimal():
            raise ValueError("MEMT_RESTORE_CONCURRENCY must be a nonnegative integer")
        return int(value)

    @staticmethod
    def admission_queue_limit(*, environment=None) -> int:
        """Maximum requests held in the bounded admission waiting queue."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_ADMISSION_QUEUE_LIMIT", "256").strip()
        if not value.isdecimal():
            raise ValueError("MEMT_ADMISSION_QUEUE_LIMIT must be a nonnegative integer")
        if int(value) <= 0:
            raise ValueError("MEMT_ADMISSION_QUEUE_LIMIT must be positive")
        return int(value)

    @staticmethod
    def restore_tenant_fair(*, environment=None) -> bool:
        """Schedule restore admissions by weighted tenant round-robin."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_RESTORE_TENANT_FAIR", "0").strip()
        if value not in ("0", "1"):
            raise ValueError("MEMT_RESTORE_TENANT_FAIR must be 0 or 1")
        return value == "1"

    @staticmethod
    def restore_finish_grace_ms(*, environment=None) -> int:
        """Short grace after a finish so an immediate follow-up stays resident."""
        environment = os.environ if environment is None else environment
        raw = environment.get("MEMT_RESTORE_FINISH_GRACE_MS", "0").strip()
        try:
            value = int(raw)
        except ValueError as error:
            raise ValueError("MEMT_RESTORE_FINISH_GRACE_MS must be a non-negative integer") from error
        if value < 0:
            raise ValueError("MEMT_RESTORE_FINISH_GRACE_MS must be a non-negative integer")
        return value

    @staticmethod
    def restore_retry_ms(*, environment=None) -> int:
        """Initial delay before an admission retry after a capacity refusal."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_RESTORE_RETRY_MS", "5").strip()
        if not value.isdecimal():
            raise ValueError("MEMT_RESTORE_RETRY_MS must be a nonnegative integer")
        return int(value)

    @staticmethod
    def restore_retry_max_ms(*, environment=None) -> int:
        """Upper bound of the adaptive admission retry delay."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_RESTORE_RETRY_MAX_MS", "25").strip()
        if not value.isdecimal():
            raise ValueError("MEMT_RESTORE_RETRY_MAX_MS must be a nonnegative integer")
        return int(value)

    @staticmethod
    def restore_admission_timeout_ms(*, environment=None) -> int:
        """How long the service queues a restore admission before returning 429."""
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "15000").strip()
        if not value.isdecimal():
            raise ValueError(
                "MEMT_RESTORE_ADMISSION_TIMEOUT_MS must be a nonnegative integer"
            )
        return int(value)

    @staticmethod
    def prefill_tile(*, environment=None) -> int:
        """Tokens one prefill forward of a published commit payload may carry.

        A write is still one native request, one receipt and one publish: the bound
        is handed to the scheduler as that request's own prefill chunk limit, so the
        payload is laid down in bounded slices and other requests' decodes fit
        between them. ``0`` leaves the split to the server's own policy.
        """
        # Runtime override (POST /memt/config) wins so a single service can sweep
        # tile sizes across arms without restarting.
        runtime_value = _runtime_config.get("prefill_tile")
        if runtime_value is not None:
            return int(runtime_value)
        environment = os.environ if environment is None else environment
        # Slicing is bit-exact against the single forward: extend attention's
        # prefix/triangle accumulation agrees (V_SCALE_ONE), and RMSNormGated's row
        # block is pinned so a short final slice reduces the same way.
        value = environment.get("MEMT_PREFILL_TILE", "64").strip()
        if not value.isdecimal():
            raise ValueError("MEMT_PREFILL_TILE must be a nonnegative integer")
        return int(value)

    @staticmethod
    def tail_alignment(native, *, backend, explicit, tile, page, window, chunk=None):
        """A split must fit the page and the deterministic backend on its first step.

        Triton's automatic scheduler alignment can be reduced to a common divisor.
        Never rewrite an operator override or a FlashInfer kernel split size.
        """
        from math import gcd

        if native is None:
            return None
        limits = [x for x in (tile, 128 if window else None, chunk) if x and x > 0]
        if native <= 0 or page <= 0:
            raise ValueError("positive deterministic prefill alignment and page required")
        if not limits:
            return native
        align = gcd(native, *limits) if backend == "triton" and not explicit else native
        if any(x % align or x % page for x in limits):
            raise ValueError(
                f"MemT prefill limits {limits} cannot split on deterministic "
                f"{backend} alignment {align} and page {page}"
            )
        return align

    @staticmethod
    def numerics_tier(*, environment=None, args=None, model=None):
        """Resolved numerics tier.

        `auto` (default) reports what the requested switches actually amount to, so a
        configuration written before this option existed keeps starting and is
        labelled honestly. Partial arithmetic profiles resolve to `custom` and make
        no batch-invariance claim. Only an explicit `fast`/`strict` can fail validation.
        """
        environment = os.environ if environment is None else environment
        value = environment.get("MEMT_NUMERICS", "auto")
        if value not in NUMERICS_TIERS:
            raise ValueError("MEMT_NUMERICS must be one of %s" % (NUMERICS_TIERS,))
        if value != "auto":
            return value
        requested = (
            [] if model == "memt-nano" else strict_numerics_pending(environment=environment)
        )
        flag = (
            bool(getattr(args, "enable_deterministic_inference", False)) if args else False
        )
        if model == "memt-nano" or (model is None and not requested):
            return "strict" if flag else "fast"
        stable_selection = model != "memt-flash" or enabled(
            "C4_STABLE_TOPK", environment=environment
        )
        if flag and len(requested) == len(STRICT_NUMERICS_SWITCHES) and stable_selection:
            return "strict"
        return "custom" if requested or flag else "fast"

    @staticmethod
    def native_flag(name, *, environment=None):
        """Use pinned SGLang's case-insensitive native boolean spelling."""
        environment = os.environ if environment is None else environment
        return str(environment.get(name, "0")).lower() in ("1", "true")

    @staticmethod
    def strict_numerics_pending(*, environment=None):
        """Active DSV4 arithmetic switches, independent of replay buffer safety."""
        environment = os.environ if environment is None else environment
        result = []
        for name in STRICT_NUMERICS_SWITCHES:
            if name == "SGLANG_DSV4_MHC_FIXED_SPLITS":
                # The dependency reads this only under the deterministic profile,
                # and then activates on presence and raises on a non-positive value
                # (patch hunk for _compute_num_split_for_mhc_pre). Swallowing the
                # parse here reported a tier the kernel would refuse later, inside
                # the first forward, after the weights were already resident.
                value = environment.get(name)
                if value is None:
                    continue
                active = value.lstrip("+").isdecimal() and int(value) > 0
                if not active and native_flag(
                    "SGLANG_DSV4_DETERMINISTIC_PROFILE", environment=environment
                ):
                    raise ValueError(
                        f"{name}={value!r} is not a positive integer; the "
                        "deterministic profile rejects it in the mHC kernel"
                    )
            else:
                active = native_flag(name, environment=environment)
            if active:
                result.append(name)
        return result

    @staticmethod
    def validate_numerics_tier(args, *, environment=None, model=None):
        """Reject a strict-only request made under `fast` instead of dropping it silently."""
        environment = os.environ if environment is None else environment
        requested = (
            [] if model == "memt-nano" else strict_numerics_pending(environment=environment)
        )
        flag = bool(getattr(args, "enable_deterministic_inference", False))
        declared = environment.get("MEMT_NUMERICS", "auto")
        tier = numerics_tier(environment=environment, args=args, model=model)
        if declared == "auto":
            # Nothing was asserted, so nothing can contradict: report and move on.
            return tier
        if tier == "strict":
            switches = () if model == "memt-nano" else STRICT_NUMERICS_SWITCHES
            missing = [name for name in switches if name not in requested]
            if model == "memt-flash" and not enabled(
                "C4_STABLE_TOPK", environment=environment
            ):
                missing.append("MEMT_EXPERIMENT_C4_STABLE_TOPK")
            if missing or not flag:
                raise ValueError(
                    "MEMT_NUMERICS=strict requires --enable-deterministic-inference"
                    + (" and " + ", ".join(missing) if missing else "")
                )
            return tier
        if flag or requested:
            raise ValueError(
                "MEMT_NUMERICS=fast does not accept %s; set MEMT_NUMERICS=strict to keep "
                "round-to-round reproducibility, or remove them to run faster"
                % ", ".join(
                    requested + (["--enable-deterministic-inference"] if flag else [])
                )
            )
        return tier

    @staticmethod
    def validate_flash_decode_graph(args):
        """Replay correctness only. Numerics tier is validated separately."""
        if not enabled("MEMORY_DECODE_GRAPH"):
            return
        # Names are listed so a typo produces an error naming the variable: enabled()
        # treats an absent switch as its default, so a misspelt one is otherwise
        # indistinguishable from one the operator never set.
        required = (
            ("MEMT_EXPERIMENT_PADDED_DECODE_QUERY", "1"),
            # The supplied overlay retains captured tensors independently of the
            # optional deterministic arithmetic profile.
            ("SGLANG_DSV4_PIN_DECODE_INTERMEDIATES", "1"),
        )
        missing = [
            name
            for name, want in required
            if not (
                native_flag(name)
                if name.startswith("SGLANG_")
                else os.environ.get(name) == want
            )
        ]
        if missing or getattr(args, "speculative_skip_dp_mlp_sync", False):
            raise ValueError(
                "Flash memory decode graph requires enabled replay safety features; "
                "missing or wrong: %s%s"
                % (
                    ", ".join(missing) or "(none)",
                    "; and --speculative-skip-dp-mlp-sync must be off"
                    if getattr(args, "speculative_skip_dp_mlp_sync", False)
                    else "",
                )
            )

    @staticmethod
    def require_flash_capture_owners():
        """Check the native lifetime API independently of top-k selection policy."""
        native = import_module("sglang.srt.models.deepseek_v4")
        if getattr(native, "DSV4_DECODE_OWNERS_API_VERSION", None) != 1:
            raise ValueError("Flash graph requires captured tensor ownership API v1")

    @staticmethod
    def validate_native_kv_capacity(actual, requested):
        if (
            enabled("REQUIRE_NATIVE_KV_CAPACITY")
            and requested is not None
            and actual < requested
        ):
            raise MemoryError(
                f"Native KV capacity was clipped from requested={requested} to actual={actual}; "
                "increase --mem-fraction-static or reduce MemT state reservations. "
                "This strict experiment requires the requested capacity before readiness."
            )

    @staticmethod
    def sync_graph_config(args):
        """Use resolved native backends for worker hooks; reject unsupported ones."""
        graph = args.cuda_graph_config
        phases = {phase: getattr(graph, phase) for phase in ("prefill", "decode")}
        for phase, config in phases.items():
            if config.backend not in ("disabled", "breakable"):
                raise ValueError(
                    f"MemT {phase} graph requires disabled or breakable backend"
                )
        args.cuda_graph_config = replace(graph, **phases)
        os.environ.update(
            {
                "MEMT_EXPERIMENT_" + phase.upper() + "_GRAPH": "1"
                if config.backend == "breakable"
                else "0"
                for phase, config in phases.items()
            }
        )
        if enabled("MEMORY_DECODE_GRAPH"):
            if phases["decode"].backend != "breakable" or not enabled("SLOT_READ"):
                raise ValueError(
                    "Memory decode graph requires breakable decode and SLOT_READ=1"
                )
            if any(overlap_phases()):
                raise ValueError("Memory decode graph requires overlap scheduling disabled")
            if getattr(args, "enable_pdmux", False):
                raise ValueError(
                    "Memory decode graph does not support concurrent PDMux streams"
                )

    @staticmethod
    def overlap_phases():
        legacy = enabled("OVERLAP")
        decode_only = enabled("DECODE_ONLY_OVERLAP")
        if decode_only and not legacy:
            raise ValueError("DECODE_ONLY_OVERLAP requires legacy OVERLAP=1")
        phases = (False, True) if decode_only else (legacy, legacy)
        names = ("PREFILL_OVERLAP", "DECODE_OVERLAP")
        if any("MEMT_EXPERIMENT_" + name in os.environ for name in names):
            explicit = tuple(enabled(name) for name in names)
            if (legacy or decode_only) and explicit != phases:
                raise ValueError("Conflicting legacy and phase-specific overlap flags")
            phases = explicit
        return phases

    @staticmethod
    def validate_overlap(args):
        requested = any(overlap_phases())
        if bool(getattr(args, "disable_overlap_schedule", False)) == requested:
            raise ValueError("Resolved native overlap does not match MemT experiment flags")

    @staticmethod
    def validate_graphs(args):
        graph = args.cuda_graph_config
        for phase in ("prefill", "decode"):
            item = (
                graph.get(phase, {}) if isinstance(graph, dict) else getattr(graph, phase)
            )
            backend = item.get("backend") if isinstance(item, dict) else item.backend
            if backend != "disabled" and not (
                backend == "breakable" and enabled(phase.upper() + "_GRAPH")
            ):
                raise ValueError(
                    f"MemT {phase} graph requires explicit breakable experiment"
                )

    @staticmethod
    def validate_query_chunks(args):
        """Query budgets follow native page geometry, not memory write-event size."""
        chunk = getattr(args, "chunked_prefill_size", None)
        if type(chunk) is int and chunk == -1:
            return
        if type(chunk) is not int or chunk <= 0 or not enabled("QUERY_CHUNKS"):
            raise ValueError("Query chunking requires QUERY_CHUNKS=1 and a positive budget")
        page = getattr(args, "page_size", None)
        # server_args.py:7639-7645 asserts chunked_prefill_size % page_size == 0, and
        # DP attention divides the operator's value by dp_size first
        # (server_args.py:5616-5620), so an 8192 budget on dp 3 arrives as 2730.
        # Checking only `chunk >= page` let that through to a bare native assert.
        if page is not None and chunk % page:
            raise ValueError(
                f"Query chunk budget {chunk} must be a multiple of native page size "
                f"{page}; note that DP attention divides the configured budget by "
                "dp_size before this check"
            )
        tile = prefill_tile()
        if tile and chunk < tile:
            raise ValueError(
                f"Query chunk budget {chunk} must be at least the commit prefill tile "
                f"{tile}; a commit slice is bounded by the request's own tile, so a "
                "smaller server budget would silently change write slicing"
            )

    @staticmethod
    def execution_identity(args):
        """Report resolved native settings, including the post-DP chunk budget."""
        graph = args.cuda_graph_config
        backends = {}
        for phase in ("prefill", "decode"):
            item = graph[phase] if isinstance(graph, dict) else getattr(graph, phase)
            backends[phase] = item["backend"] if isinstance(item, dict) else item.backend
        prefill, decode = overlap_phases()
        from dataclasses import asdict

        from .query_coalescing import config_from_env

        coalescing = config_from_env()
        result = dict(
            graph_backends=backends,
            # A memory decode graph is not a single switch: it implies a reader, a
            # query geometry, a selection policy and captured-tensor ownership.
            # Recording them here keeps the run identity self-describing, so an arm
            # cannot be described as "graph on" while its selection policy differs
            # from the model the numbers were attributed to.
            memory_decode_graph=dict(
                enabled=enabled("MEMORY_DECODE_GRAPH"),
                slot_read=enabled("SLOT_READ"),
                padded_decode_query=enabled("PADDED_DECODE_QUERY"),
                c4_stable_topk=enabled("C4_STABLE_TOPK"),
                pin_decode_intermediates=native_flag("SGLANG_DSV4_PIN_DECODE_INTERMEDIATES"),
            ),
            metadata_cache=enabled("METADATA_CACHE"),
            slot_read=enabled("SLOT_READ"),
            nano_compile=enabled("NANO_COMPILE"),
            commit_plan_cache=enabled("COMMIT_PLAN_CACHE"),
            padded_decode_query=enabled("PADDED_DECODE_QUERY"),
            require_native_kv_capacity=enabled("REQUIRE_NATIVE_KV_CAPACITY"),
            commit_chunk_policy=commit_chunk_policy(),
            commit_semantics_version="atomic-fresh-kv-v1",
            prefill_overlap=prefill,
            decode_overlap=decode,
            query_coalescing=asdict(coalescing) if coalescing else None,
            disable_overlap_schedule=args.disable_overlap_schedule,
            query_chunk_per_rank=args.chunked_prefill_size,
        )
        return result

admission_queue_limit = Features.admission_queue_limit
candidate_slots_per_transaction = Features.candidate_slots_per_transaction
commit_chunk_policy = Features.commit_chunk_policy
commit_continuation = Features.commit_continuation
commit_merge = Features.commit_merge
continuation_shrink = Features.continuation_shrink
commit_read_pinned = Features.commit_read_pinned
enabled = Features.enabled
execution_identity = Features.execution_identity
freeze_gc_after_warmup = Features.freeze_gc_after_warmup
get_runtime = Features.get_runtime
native_flag = Features.native_flag
numerics_tier = Features.numerics_tier
overlap_phases = Features.overlap_phases
prefill_tile = Features.prefill_tile
require_flash_capture_owners = Features.require_flash_capture_owners
restore_admission_timeout_ms = Features.restore_admission_timeout_ms
restore_concurrency_limit = Features.restore_concurrency_limit
restore_finish_grace_ms = Features.restore_finish_grace_ms
restore_retry_max_ms = Features.restore_retry_max_ms
restore_retry_ms = Features.restore_retry_ms
restore_tenant_fair = Features.restore_tenant_fair
runtime_config = Features.runtime_config
set_runtime = Features.set_runtime
strict_numerics_pending = Features.strict_numerics_pending
sync_graph_config = Features.sync_graph_config
tail_alignment = Features.tail_alignment
validate_flash_decode_graph = Features.validate_flash_decode_graph
validate_graphs = Features.validate_graphs
validate_native_kv_capacity = Features.validate_native_kv_capacity
validate_numerics_tier = Features.validate_numerics_tier
validate_overlap = Features.validate_overlap
validate_query_chunks = Features.validate_query_chunks







































# Numerics tiers, the Flash capture-ownership gate and the stable-C4
# selector require the bundled SGLang patch, so they ship with it.


NUMERICS_TIERS = ("auto", "fast", "strict")
# These switches select the optional DSV4 reproducibility profile. Tensor
# lifetime and replay buffer geometry are enforced independently of this policy.
STRICT_NUMERICS_SWITCHES = (
    "SGLANG_DSV4_DETERMINISTIC_PROFILE",
    "SGLANG_DSV4_MHC_FIXED_SPLITS",
    "SGLANG_DSV4_ISOLATE_PREFILL_DECODE",
    "SGLANG_DSV4_MOE_COMBINE_FP32",
)


























