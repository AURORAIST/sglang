"""Load ``sglang.srt.memory`` on a machine that cannot import all of SGLang.

``sglang/__init__.py`` pulls in POSIX-only modules, so importing the real
package fails on Windows. The memory package only needs its own sibling
modules plus two native boundaries, so this module registers thin package
stubs and loads the files by path. It keeps the tests honest about what is
under test: SGLang's lifecycle code, not torch.

The stubs are installed at import time because test modules import
``sglang.srt.memory.*`` while they are being collected.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

MEMORY_DIR = (
    Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt" / "memory"
)
LEDGER_DIR = (
    Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt" / "ledger"
)
MODELS_DIR = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "srt"
    / "models"
    / "memt"
    / "common"
)
DEBUG_DIR = (
    Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt" / "debug"
)
MEMORY_MODULES = (
    "counts",
    "policy",
    "config",
    "host",
    "mount",
    "allocation",
    "control",
    "validation",
    "startup",
)


def _stub_package(name: str) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module


def _load(name: str) -> types.ModuleType:
    full = f"sglang.srt.memory.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, MEMORY_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def _load_path(full: str, path: Path) -> types.ModuleType:
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


for _package in (
    "sglang",
    "sglang.srt",
    "sglang.srt.memory",
    "sglang.srt.managers",
):
    _stub_package(_package)

# Startup validation imports the model identity table; that file only needs
# ``collections.abc``, so load it by path instead of importing the model stack.
for _package in (
    "sglang.srt.models",
    "sglang.srt.models.memt",
    "sglang.srt.models.memt.common",
):
    _stub_package(_package)
_load_path("sglang.srt.models.memt.common.hf_config", MODELS_DIR / "hf_config.py")

# The eager executor emits opt-in probes on every step. The probe file is
# stdlib-only, so it is loaded by path instead of importing the torch-bearing
# debug package.
_stub_package("sglang.srt.debug")
_load_path("sglang.srt.debug.probe", DEBUG_DIR / "probe.py")
sys.modules["sglang.srt.debug"].probe = sys.modules["sglang.srt.debug.probe"]

# The runtime now lives in-tree as sglang.srt.memory.{protocol,runtime}, so the
# stub package points at the real directory for those subpackages to resolve.
sys.modules["sglang.srt.memory"].__path__ = [str(MEMORY_DIR)]

# The memory runtime feeds the global cost ledger, so tests that run a publish
# need the sibling package importable even though it does not live under memory.
_stub_package("sglang.srt.ledger")
sys.modules["sglang.srt.ledger"].__path__ = [str(LEDGER_DIR)]

# Native boundary used by session open and admission; the real module imports
# torch and the whole SGLang runtime.
_io_struct = types.ModuleType("sglang.srt.managers.io_struct")


class _AbortReq:
    def __init__(self, rid: str, abort_message: str | None = None):
        self.rid = rid
        self.abort_message = abort_message


class _OpenSessionReqOutput:
    def __init__(self, session_id: str, success: bool):
        self.session_id = session_id
        self.success = success


class _CloseSessionReqInput:
    def __init__(self, session_id: str):
        self.session_id = session_id


_io_struct.AbortReq = _AbortReq
_io_struct.OpenSessionReqOutput = _OpenSessionReqOutput
_io_struct.CloseSessionReqInput = _CloseSessionReqInput
sys.modules["sglang.srt.managers.io_struct"] = _io_struct

# Terminal reason marker used by the retirement path.
_schedule_batch = types.ModuleType("sglang.srt.managers.schedule_batch")


class _FinishAbort:
    pass


_schedule_batch.FINISH_ABORT = _FinishAbort
sys.modules["sglang.srt.managers.schedule_batch"] = _schedule_batch

MODULES = {name: _load(name) for name in MEMORY_MODULES}
