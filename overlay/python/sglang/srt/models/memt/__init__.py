"""Model-specific configuration and serving implementations.

Importing this package registers every published MemT config with
``AutoConfig``. The registry scans only top-level modules, so these subpackage
``hf_config`` modules are never imported on their own; without an explicit
registration the loader falls back to the checkpoint's remote-code config, which
keeps the backbone under ``backbone_configs`` and therefore lacks the flat
``num_attention_heads``/``hidden_size`` fields SGLang's ModelConfig derives shapes
from.
"""

from sglang.srt.models.memt.deepseek.hf_config import register_deepseek_config
from sglang.srt.models.memt.nemotron.hf_config import register_nemotron_config
from sglang.srt.models.memt.qwen.hf_config import register_qwen_config

register_deepseek_config()
register_nemotron_config()
register_qwen_config()
