import subprocess
import sys
from pathlib import Path


def test_core_imports_and_nano_pro_identities_do_not_load_heavy_dependencies():
    source_dir = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import importlib
import sys

sys.path.insert(0, {str(source_dir)!r})
for module_name in (
    "memt_core",
    "memt_core.protocol",
    "memt_core.protocol.constants",
    "memt_core.protocol.requests",
    "memt_core.protocol.session",
    "memt_core.hf_config",
    "memt_core.snapshot_identity",
):
    importlib.import_module(module_name)

from memt_core.snapshot_identity import snapshot_identity

class Tokenizer:
    chat_template = "template"

    def get_vocab(self):
        return {{"token": 0}}

for model_type in ("memt_qwen3_5_moe", "memt_nemotron_h"):
    config = {{
        "model_type": model_type,
        "backbone_configs": {{"hidden_size": 1}},
        "memt": {{"version": 1}},
    }}
    snapshot_identity(config, Tokenizer())

unexpected = {{"sglang", "torch", "transformers"}} & sys.modules.keys()
assert not unexpected, f"Unexpected heavy imports: {{sorted(unexpected)}}"
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
