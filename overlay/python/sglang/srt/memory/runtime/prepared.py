"""Per-forward immutable token/slot metadata shared across memory layers."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedGroup:
    slot_ids: tuple[int, ...]
    lengths: tuple[int, ...]
    indices: torch.Tensor | None
    span: tuple[int, int] | None
    slots: torch.Tensor | None
    token_count: int
    read_slot_ids: tuple[int, ...] | None = None



class Prepared:
    @staticmethod
    def prepare_group(
        plan,
        sessions,
        device,
        *,
        commit,
        slot_read,
        contiguous_reads=True,
        pinned_reads=False,
    ):
        samples = tuple(
            sample
            for sample in plan.samples
            if (sample.request.operation == "commit") == commit
            and (commit or sessions.reads_physical(sample.request))
        )
        if not samples:
            return None
        slot_ids = tuple(sessions.requests[sample.request.rid].slot for sample in samples)
        # A commit that arrives in several segments must read against the state the
        # transaction started with, not against the previous segment's write state.
        read_slot_ids = None
        if commit and pinned_reads:
            published = tuple(
                (
                    handle.slot
                    if (handle := sessions.pool.published(sample.request.session))
                    is not None
                    else sessions.requests[sample.request.rid].slot
                )
                for sample in samples
            )
            read_slot_ids = published
        lengths = tuple(sample.stop - sample.start for sample in samples)
        contiguous = (
            contiguous_reads
            and not commit
            and all(a.stop == b.start for a, b in zip(samples, samples[1:]))
        )
        span = (samples[0].start, samples[-1].stop) if contiguous else None
        indices = (
            None
            if span is not None
            else torch.cat(
                [
                    torch.arange(sample.start, sample.stop, device=device)
                    for sample in samples
                ]
            )
        )
        slots = (
            torch.tensor(slot_ids, device=device, dtype=torch.int64)
            if commit or slot_read
            else None
        )
        return PreparedGroup(slot_ids, lengths, indices, span, slots, sum(lengths), read_slot_ids)

prepare_group = Prepared.prepare_group

