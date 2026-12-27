"""Read-only batch planning against SGLang 0.5.16's duck-typed fields."""

from dataclasses import dataclass

from sglang.srt.memory.protocol import MemoryRequest, is_memt_rid


@dataclass(frozen=True)
class Sample:
    request: MemoryRequest
    start: int
    stop: int
    prefix_length: int
    decode: bool


@dataclass(frozen=True)
class StepPlan:
    samples: tuple[Sample, ...]
    token_count: int

    @classmethod
    def from_batch(cls, batch, commit_prefixes=None) -> "StepPlan":
        # fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1:
        # forward_batch_info.py:454,476-477,493; DP idle conversion:1273-1324.
        mode = batch.forward_mode
        original_mode = getattr(batch, "_original_forward_mode", None) or mode
        rids = batch.rids or []
        if mode.is_idle() or original_mode.is_idle() or not any(map(is_memt_rid, rids)):
            return cls((), 0)
        decode = mode.is_decode()
        if not decode and not mode.is_extend():
            raise ValueError("MemT requires eager extend or decode batches")
        if decode:
            lengths, prefixes = [1] * len(rids), [0] * len(rids)
        else:
            lengths = batch.extend_seq_lens_cpu
            prefixes = batch.extend_prefix_lens_cpu
        if (
            lengths is None
            or prefixes is None
            or len(lengths) < len(rids)
            or len(prefixes) < len(rids)
        ):
            raise ValueError("Missing CPU request lengths for MemT planning")
        samples, touched, offset = [], set(), 0
        for rid, length, prefix in zip(rids, lengths, prefixes, strict=False):
            if (
                type(length) is not int
                or length < 1
                or type(prefix) is not int
                or prefix < 0
            ):
                raise ValueError("Invalid request token span")
            if is_memt_rid(rid):
                request = MemoryRequest.from_rid(rid)
                if request.session in touched:
                    raise ValueError("A step must contain independent MemT sessions")
                touched.add(request.session)
                if request.operation == "commit" and decode:
                    raise ValueError("commit cannot decode")
                # A commit segment that continues the previous one arrives with
                # that prefix in its own input, so the step sees prefix > 0 while
                # it still bills only the new tokens. The carried length comes
                # from admission: it is the only place that knows what was
                # prepended.
                carried = (
                    0 if commit_prefixes is None else int(commit_prefixes.get(rid, 0))
                )
                if request.operation == "commit" and prefix != carried:
                    # The scheduler slices one commit payload into prefills of
                    # its own: a slice is a prefix extension of the same native
                    # request, so the prefix is what the earlier slices already
                    # wrote and the rows are the next slice of the payload. A
                    # prefix that admission did not write (a cached one) has no
                    # matching rows in the candidate and cannot be continued.
                    if prefix + length > request.length:
                        raise ValueError(
                            "A commit slice lies outside its payload; no state published"
                        )
                samples.append(Sample(request, offset, offset + length, prefix, decode))
            offset += length
        non_padding = getattr(batch, "num_token_non_padded_cpu", None)
        if non_padding is not None and offset > non_padding:
            raise ValueError("Request spans include padding tokens")
        return cls(tuple(samples), offset)
