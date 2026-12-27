import json
import xml.etree.ElementTree as ET

import pytest

from memledger_lab.characterization.plot_divergence import plot_report, series_from
from memledger_lab.plotting.svg import line_chart


def test_line_chart_writes_a_self_contained_svg(tmp_path):
    path = tmp_path / "chart.svg"
    line_chart(
        [
            {"name": "A-B", "points": [(0, 0.1), (1, 0.01), (2, 0.001)]},
            {"name": "A-C", "points": [(0, 0.0), (1, 0.0), (2, 0.0)]},
        ],
        path,
        title="divergence <= threshold",
        x_label="layer",
        y_label="relative L2 error",
        log_y=True,
        threshold=1e-3,
    )
    text = path.read_text(encoding="utf8")
    assert text.startswith("<svg")
    assert text.rstrip().endswith("</svg>")
    assert "A-B" in text and "divergence" in text
    ET.parse(path)


def test_empty_input_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="nothing to plot"):
        line_chart([], tmp_path / "x.svg")


def test_plot_report_reads_a_probe_payload(tmp_path):
    payload = {
        "model": "MemT-1.0-Nano",
        "pairs": {
            "A-B": [
                {"layer": 0, "relative_l2": 0.2, "cosine": 0.9, "max_abs": 0.1},
                {"layer": 1, "relative_l2": 0.02, "cosine": 0.99, "max_abs": 0.01},
            ]
        },
    }
    source = tmp_path / "divergence.json"
    source.write_text(json.dumps(payload), encoding="utf8")
    series = series_from(payload)
    assert series[0]["points"] == [(0, 0.2), (1, 0.02)]
    out = plot_report(source, tmp_path / "figure.svg")
    assert out.exists()
