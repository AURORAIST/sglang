from copy import deepcopy

import pytest

from sglang.srt.models.memt.common.hf_config import (
    MODEL_TYPES,
    memt_model,
    validate_fixed_fields,
)


class Config:
    def __init__(self, model_type):
        self.model_type = model_type

    def to_dict(self):
        return {"model_type": self.model_type}


@pytest.mark.parametrize(
    ("model_type", "family"),
    [
        ("memt_qwen3_5_moe", "memt-nano"),
        ("memt_deepseek_v4", "memt-flash"),
        ("memt_nemotron_h", "memt-pro"),
    ],
)
def test_memt_model_maps_published_model_types(model_type, family):
    assert MODEL_TYPES[model_type] == family
    assert memt_model({"model_type": model_type}) == family
    assert memt_model(Config(model_type)) == family


def test_memt_model_returns_none_for_unknown_or_missing_type():
    assert memt_model({}) is None
    assert memt_model({"model_type": "unknown"}) is None
    assert memt_model(Config("unknown")) is None


def fixed_fields():
    return {
        "hidden_size": 8,
        "use_cache": True,
        "ratios": [1, 2.5, False],
        "kernel": {"name": "raw", "block_size": 4},
    }


def test_validate_fixed_fields_accepts_exact_nested_fields_and_variables():
    fields = deepcopy(fixed_fields())
    fields["revision"] = {"arbitrary": ["value"]}
    original = deepcopy(fields)

    validate_fixed_fields(
        fields,
        fixed_fields(),
        section="model",
        exact=True,
        variable_fields=("revision",),
    )

    assert fields == original


def test_validate_fixed_fields_non_exact_allows_unknown_and_absent_none():
    fields = {"revision": "main", "future_option": True}
    original = deepcopy(fields)

    validate_fixed_fields(
        fields,
        {"quantization_config": None},
        section="model",
        variable_fields=("revision",),
    )

    assert fields == original


def test_validate_fixed_fields_requires_variable_fields_outside_exact_mode():
    with pytest.raises(ValueError) as error:
        validate_fixed_fields(
            {}, {}, section="model", variable_fields=("revision",)
        )
    assert str(error.value) == (
        "Invalid model fields: missing=['revision'], unknown=[]"
    )


def test_validate_fixed_fields_exact_reports_missing_and_unknown_fields():
    with pytest.raises(ValueError) as error:
        validate_fixed_fields(
            {"a": 1, "c": 3},
            {"a": 1, "b": 2},
            section="model",
            exact=True,
            variable_fields=("revision",),
        )
    assert str(error.value) == (
        "Invalid model fields: missing=['b', 'revision'], unknown=['c']"
    )


def test_validate_fixed_fields_nested_mappings_are_exact():
    fields = deepcopy(fixed_fields())
    fields["kernel"]["future_option"] = True

    with pytest.raises(ValueError) as error:
        validate_fixed_fields(fields, fixed_fields(), section="model")
    assert str(error.value) == (
        "Invalid model.kernel fields: missing=[], unknown=['future_option']"
    )


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (True, 1),
        (1.0, 1),
        ([1, 2], [1, 2, 3]),
        ([1, True], [1, 1]),
        (None, {"nested": 1}),
    ],
)
def test_validate_fixed_fields_checks_value_types_and_list_lengths(actual, expected):
    message = (
        "model.field must be an object"
        if isinstance(expected, dict)
        else "Unsupported model.field"
    )
    with pytest.raises(ValueError, match=message):
        validate_fixed_fields(
            {"field": actual}, {"field": expected}, section="model"
        )


def test_validate_fixed_fields_requires_a_mapping_at_top_level():
    with pytest.raises(ValueError, match="model must be an object"):
        validate_fixed_fields([], {}, section="model")
