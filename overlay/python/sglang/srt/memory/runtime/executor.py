"""Eager baseline: execute independent samples with one shared step lifecycle."""

from copy import copy

import torch

from sglang.srt.debug import probe
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime.features import commit_read_pinned, enabled
from sglang.srt.memory.runtime.plan import StepPlan
from sglang.srt.memory.runtime.prepared import prepare_group
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions



class Executor:
    @staticmethod
    def _metadata_stream(device):
        """Partition every device metadata buffer by its actual creation stream."""
        return torch.cuda.current_stream(device) if device.type == "cuda" else None

_metadata_stream = Executor._metadata_stream



class MemoryRuntime:
    def __init__(self, pool: StatePool):
        self.pool = pool
        self.plan: StepPlan | None = None
        self._layers: set[int] = set()
        self.worker_sessions = WorkerSessions(pool)
        self.kv_sessions = set()
        self.metadata_cache = enabled("METADATA_CACHE")
        self.slot_read = enabled("SLOT_READ")
        self.padded_decode_query = enabled("PADDED_DECODE_QUERY")
        self.commit_read_pinned = commit_read_pinned()
        self._prepared_groups = {}

    def begin(self, forward_batch) -> StepPlan:
        if self.plan is not None:
            raise SessionError("Previous step has not finished")
        batch = copy(forward_batch)
        batch.rids = [
            (
                rid
                if rid in self.worker_sessions.requests
                and not self.worker_sessions.requests[rid].complete
                else "retired"
            )
            for rid in (forward_batch.rids or [])
        ]
        plan = StepPlan.from_batch(batch, self._commit_prefixes(batch))
        probe.emit_memory_state(
            plan=plan,
            pool=self.pool,
            worker_sessions=self.worker_sessions,
        )
        self.plan = plan
        return plan

    def _commit_prefixes(self, batch) -> dict:
        """Carried prefix per commit segment, as admission negotiated it."""
        prefixes = {}
        for rid in batch.rids or ():
            record = self.worker_sessions.requests.get(rid)
            carried = getattr(record, "carried", 0) if record is not None else 0
            if carried:
                prefixes[rid] = carried
        return prefixes

    @torch.no_grad()
    def run_layer(
        self, layer: int, hidden: torch.Tensor, output: torch.Tensor, compute
    ) -> torch.Tensor:
        """Execute prepared samples and fill caller-owned residual rows."""
        if self.plan is None or layer in self._layers or layer not in self.pool.storage:
            raise SessionError("Each registered memory layer must run once per step")
        if (
            hidden.ndim != 2
            or output.ndim != 2
            or len(hidden) != len(output)
            or len(hidden) < self.plan.token_count
        ):
            raise ValueError("Expected token-row hidden and residual buffers")
        if hidden.device != output.device or hidden.dtype != output.dtype:
            raise ValueError("Residual buffer must match hidden dtype and device")
        if (
            hidden.numel()
            and output.numel()
            and hidden.untyped_storage().data_ptr()
            == output.untyped_storage().data_ptr()
        ):
            raise ValueError("Residual buffer must not alias hidden states")
        output.zero_()
        self._run_prepared(layer, hidden, output, compute)
        self._layers.add(layer)
        return output

    def _run_prepared(self, layer, hidden, output, compute):
        if (
            self.padded_decode_query
            and self.slot_read
            and self.plan.samples
            and all(
                s.decode and s.request.operation == "query" for s in self.plan.samples
            )
        ):
            self._run_padded_query(layer, hidden, output, compute)
            return
        baseline_layout = not (self.metadata_cache or self.slot_read)
        for commit in (False, True):
            key = (commit, hidden.device, _metadata_stream(hidden.device))
            if not self.metadata_cache or key not in self._prepared_groups:
                group = prepare_group(
                    self.plan,
                    self.worker_sessions,
                    hidden.device,
                    commit=commit,
                    slot_read=self.slot_read,
                    contiguous_reads=not baseline_layout,
                    pinned_reads=self.commit_read_pinned,
                )
                if self.metadata_cache:
                    self._prepared_groups[key] = group
            else:
                group = self._prepared_groups[key]
            if group is None:
                continue
            rows = (
                hidden[slice(*group.span)]
                if group.span is not None
                else hidden.index_select(0, group.indices)
            )
            slot_reader = getattr(compute, "packed_query_slots", None)
            if not commit and self.slot_read and callable(slot_reader):
                residual, final = slot_reader(
                    rows,
                    self.pool.storage[layer][:, 0],
                    group.slots,
                    lengths=group.lengths,
                )
            else:
                # Writers read a copy of their private candidate state. Queries
                # may share a single published snapshot, which readers never mutate.
                states = (
                    self.pool.storage[layer][group.slot_ids[0]]
                    if not baseline_layout and not commit and len(group.slot_ids) == 1
                    else torch.cat(
                        [self.pool.storage[layer][slot] for slot in group.slot_ids]
                    )
                )
                # Commit segments read the transaction-start snapshot and only
                # advance their own write state, matching one uninterrupted pass.
                read_states = states
                if (
                    commit
                    and self.commit_read_pinned
                    and group.read_slot_ids is not None
                ):
                    read_states = torch.cat(
                        [
                            self.pool.storage[layer][slot]
                            for slot in group.read_slot_ids
                        ]
                    )
                residual, final = compute.packed(
                    rows,
                    read_states,
                    lengths=list(group.lengths) if baseline_layout else group.lengths,
                    commit=commit,
                    write_states=states,
                )
                if commit:
                    probe.emit_commit_tensors(
                        layer=layer,
                        rids=[s.request.rid for s in self.plan.samples if s.request.operation == "commit"],
                        hidden=rows,
                        lengths=group.lengths,
                        read_states=read_states,
                        write_states=states,
                        final=final,
                    )
            if (
                residual.shape != (group.token_count, output.shape[1])
                or residual.dtype != output.dtype
            ):
                raise RuntimeError("Packed memory output invariant violated")
            if group.span is not None:
                output[slice(*group.span)].copy_(residual)
            else:
                output.index_copy_(0, group.indices, residual)
            if commit:
                self.pool.storage[layer].index_copy_(0, group.slots, final.unsqueeze(1))

    def _run_padded_query(self, layer, hidden, output, compute):
        """Keep the native decode row geometry in the compiled reference too."""
        key = (False, hidden.device, _metadata_stream(hidden.device))
        if not self.metadata_cache or key not in self._prepared_groups:
            group = prepare_group(
                self.plan,
                self.worker_sessions,
                hidden.device,
                commit=False,
                slot_read=True,
            )
            if self.metadata_cache:
                self._prepared_groups[key] = group
        else:
            group = self._prepared_groups[key]
        if group is None:
            return
        reader = getattr(compute, "packed_query_slots", None)
        if not callable(reader):
            raise RuntimeError("Padded decode query requires a masked slot reader")
        slot_key = (
            "padded_decode",
            hidden.device,
            len(hidden),
            _metadata_stream(hidden.device),
        )
        if not self.metadata_cache or slot_key not in self._prepared_groups:
            slots = torch.full(
                (len(hidden),), -1, dtype=torch.int64, device=hidden.device
            )
            if group.span is not None:
                slots[slice(*group.span)].copy_(group.slots)
            else:
                slots.index_copy_(0, group.indices, group.slots)
            if self.metadata_cache:
                self._prepared_groups[slot_key] = slots
        else:
            slots = self._prepared_groups[slot_key]
        residual, final = reader(
            hidden, self.pool.storage[layer][:, 0], slots, lengths=(1,) * len(hidden)
        )
        if (
            final is not None
            or residual.shape != output.shape
            or residual.dtype != output.dtype
        ):
            raise RuntimeError("Padded read-only decode invariant violated")
        output.copy_(torch.where(slots[:, None] >= 0, residual, 0))

    def finish(self, success: bool) -> None:
        if self.plan is None:
            raise SessionError("No active memory step")
        try:
            if not success:
                return
            if self.plan.samples and self._layers != self.pool.storage.keys():
                raise SessionError("Not all memory layers executed")
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                    )
            residency = self.worker_sessions.residency
            if residency is not None and residency.eviction is not None:
                for sample in self.plan.samples:
                    self.worker_sessions.note_request_access(sample.request.rid)
        finally:
            self.plan = None
            self._layers.clear()
            self._prepared_groups = {}
