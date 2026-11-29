from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_sdbs_sim2real.py"
SPEC = importlib.util.spec_from_file_location("prepare_sdbs_sim2real", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_parse_segments_preserves_modalities():
    line = "C 2 H 6 1HNMR 1.2 2.3 13CNMR 20.0 IR " + " ".join(["95"] * 400) + " MS 31.0 100.0"
    segments = MODULE.parse_segments(line)
    assert segments["1HNMR"] == [1.2, 2.3]
    assert segments["13CNMR"] == [20.0]
    assert len(segments["IR"]) == 400
    assert segments["MS"] == [31.0, 100.0]


def test_ir_section_inverts_transmittance_and_uses_descending_axis():
    transmittance = np.full(400, 100.0)
    transmittance[100] = 0.0
    section, count = MODULE.ir_section(transmittance.tolist())
    expected_wavenumber = round(float(np.linspace(4000.0, 400.0, 400)[100]), 2)
    assert count == 1
    assert str(expected_wavenumber) in section
    assert '"Intensities": "1.0"' in section


def test_ms_section_normalizes_and_filters_weak_peaks():
    section, count = MODULE.ms_section([10.0, 5.0, 20.0, 50.0, 30.0, 100.0])
    assert count == 2
    assert '"mzs": "20.0,30.0"' in section
    assert '"Intensities": "0.5,1.0"' in section


def test_output_modalities_include_all_three_two_spectrum_pairs():
    assert MODULE.OUTPUT_MODALITIES["nmr_ir"] == ("1H", "13C", "IR")
    assert MODULE.OUTPUT_MODALITIES["nmr_ms"] == ("1H", "13C", "MS")
    assert MODULE.OUTPUT_MODALITIES["ir_ms"] == ("IR", "MS")
    assert set(MODULE.OUTPUT_MODALITIES) == {
        "nmr",
        "ir",
        "ms",
        "nmr_ir",
        "nmr_ms",
        "ir_ms",
        "all",
    }
