from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "build_sdbs_pair_inputs.py"
SPEC = importlib.util.spec_from_file_location("build_sdbs_pair_inputs", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_section_extraction_and_pair_prompt_preserve_audited_payloads():
    nmr = 'Given multiple spectra, they are Carbon-13 Nuclear Magnetic Resonance {"C-shifts": "1"}, Proton Nuclear Magnetic Resonance {"H-shifts": "2"}. All of these spectra are determined by the same compound.'
    ir = 'Given Infrared Spectrum {"Wavenumbers": "3", "Intensities": "1"}, the spectra data includes the measured peak positions.'
    ms = 'Given Mass spectrum data {"mzs": "4", "Intensities": "1"}, the spectra data includes the measured peak positions.'
    sections = [
        MODULE.section_from_prompt("nmr", nmr),
        MODULE.section_from_prompt("ir", ir),
        MODULE.section_from_prompt("ms", ms),
    ]
    assert sections[0].startswith("Carbon-13 Nuclear Magnetic Resonance")
    assert sections[1].startswith("Infrared Spectrum")
    assert sections[2].startswith("Mass spectrum data")
    assert "Infrared Spectrum" in MODULE.multi_prompt(sections[:2])
