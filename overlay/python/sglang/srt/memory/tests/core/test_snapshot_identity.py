from copy import deepcopy

import pytest

from sglang.srt.models.memt.common.snapshot_identity import snapshot_identity


NANO_DIGEST = "e0da966cacbc0ee53ed1f39241b77ddc6340ef4245c9d75c147ffba97544dbc8"
PRO_DIGEST = "933db73206b0a846f12e83f1aa5978ad5a0112074db30284329dbbc14989f4e9"
TEMPLATE = "{{ messages }}"
VOCABULARY = {"<pad>": 0, "hello": 1, "世界": 2}
BACKBONE = {"hidden_size": 16, "num_layers": 2, "use_cache": True}
MEMT = {"memory_size": 32, "window": 4}
NANO_CONFIG = {
    "model_type": "memt_qwen3_5_moe",
    "backbone_configs": BACKBONE,
    "memt": MEMT,
}
PRO_CONFIG = {
    "model_type": "memt_nemotron_h",
    "backbone_configs": BACKBONE,
    "memt": MEMT,
}


class Tokenizer:
    def __init__(self, vocabulary=None):
        self.chat_template = TEMPLATE
        self.vocabulary = deepcopy(VOCABULARY if vocabulary is None else vocabulary)

    def get_vocab(self):
        return self.vocabulary


class Config:
    def __init__(self, fields):
        self.fields = fields
        self.to_dict_calls = 0

    def to_dict(self):
        self.to_dict_calls += 1
        return self.fields


@pytest.mark.parametrize(
    ("config", "expected"),
    [(NANO_CONFIG, NANO_DIGEST), (PRO_CONFIG, PRO_DIGEST)],
)
def test_nano_and_pro_snapshot_identities_are_stable_and_do_not_mutate_inputs(
    config, expected
):
    original = deepcopy(config)
    tokenizer = Tokenizer()
    original_vocabulary = deepcopy(tokenizer.vocabulary)

    first = snapshot_identity(config, tokenizer)
    second = snapshot_identity(config, tokenizer)

    assert first == expected
    assert second == expected
    assert len(first) == 64
    assert config == original
    assert tokenizer.vocabulary == original_vocabulary
    assert tokenizer.chat_template == TEMPLATE


def test_snapshot_identity_is_stable_across_mapping_order_and_ignores_other_fields():
    reordered = {
        "unhashed_checkpoint_metadata": {"revision": "new"},
        "memt": dict(reversed(list(MEMT.items()))),
        "backbone_configs": dict(reversed(list(BACKBONE.items()))),
        "model_type": "memt_qwen3_5_moe",
    }
    tokenizer = Tokenizer(dict(reversed(list(VOCABULARY.items()))))

    assert snapshot_identity(reordered, tokenizer) == NANO_DIGEST


def test_snapshot_identity_accepts_config_objects_without_mutating_their_fields():
    fields = deepcopy(PRO_CONFIG)
    original = deepcopy(fields)
    config = Config(fields)

    assert snapshot_identity(config, Tokenizer()) == PRO_DIGEST
    assert config.to_dict_calls == 1
    assert config.fields == original


def test_snapshot_identity_rejects_unknown_model_type():
    with pytest.raises(ValueError, match="Unsupported HF memory identity"):
        snapshot_identity({"model_type": "unknown"}, Tokenizer())
