"""Synchronous, lossless transfer of complete Published memory slots."""

import torch

from sglang.srt.memory.protocol import SessionError


class TransferError(SessionError):
    def __init__(self, message, *, settled):
        super().__init__(message)
        self.settled = settled


class TransferManager:
    def __init__(self, gpu_pool, host_pool):
        self.gpu = gpu_pool
        self.host = host_pool

    def copy_gpu_to_host(self, gpu, host):
        self._copy(gpu, host, to_host=True)

    def copy_host_to_gpu(self, host, gpu):
        self._copy(gpu, host, to_host=False)

    def _copy(self, gpu, host, *, to_host):
        slot = self.gpu.validate(gpu, owner=host.owner, role="published")
        gpu_layers = {layer: tensor[slot] for layer, tensor in self.gpu.storage.items()}
        with self.host.borrow(host, gpu.owner) as host_layers:
            if gpu_layers.keys() != host_layers.keys() or any(
                tensor.shape != host_layers[layer].shape
                or tensor.dtype != torch.float32
                or host_layers[layer].dtype != torch.float32
                or host_layers[layer].device.type != "cpu"
                for layer, tensor in gpu_layers.items()
            ):
                raise TransferError("MemT transfer layout mismatch", settled=True)
            device = next(iter(gpu_layers.values())).device
            stream = (
                torch.cuda.current_stream(device) if device.type == "cuda" else None
            )
            source, destination = (
                (gpu_layers, host_layers) if to_host else (host_layers, gpu_layers)
            )
            try:
                for layer in source:
                    destination[layer].copy_(source[layer], non_blocking=False)
            except RuntimeError as error:
                try:
                    if stream is not None:
                        stream.synchronize()
                except RuntimeError as sync_error:
                    raise TransferError(str(sync_error), settled=False) from error
                raise TransferError(str(error), settled=True) from error
            if stream is not None:
                try:
                    stream.synchronize()
                except RuntimeError as error:
                    raise TransferError(str(error), settled=False) from error
