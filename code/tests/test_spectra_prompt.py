from specrag.data.spectra_prompt import available_modalities, parse_prompt_spectra

# A real MSD multispec prompt (abbreviated) exercising every section. Note that
# "C-shifts"/"H-shifts" appear in BOTH the 1D NMR sections and the HSQC section.
REAL_PROMPT = (
    'Given multiple spectra, they are '
    'Carbon-13 Nuclear Magnetic Resonance {"C-shifts": "139.25,131.31,47.17", "Intensities": "0.26,0.98,0.24"}, '
    'Proton Nuclear Magnetic Resonance {"H-shifts": "9.33,9.32,6.48", "Intensities": "0.61,1.0,0.85"}, '
    'Heteronuclear Single Quantum Coherence {"H-shifts": "4.47,7.31", "C-shifts": "33.71,128.81", "Intensities": "1.0,1.0"}, '
    'Infrared Spectrum {"Wavenumbers": "3713.84,1414.56", "Intensities": "0.12,0.89", "Widths": "1.73,2.27"}, '
    'Mass spectrum data {"mzs": "65.04,91.05", "Intensities": "0.87,1.0"}. '
    'Please answer strictly in the format ##SMILES: .'
)


def test_parses_each_modality_section_without_conflation():
    spec = parse_prompt_spectra(REAL_PROMPT)
    assert spec["c"] == [139.25, 131.31, 47.17]
    assert spec["h"] == [9.33, 9.32, 6.48]
    # HSQC C/H-shifts must NOT be confused with the 1D sections
    assert spec["hsqc"] == [(4.47, 33.71), (7.31, 128.81)]
    assert spec["ir"][0] == 3713.84
    assert spec["ms"] == [65.04, 91.05]
    assert available_modalities(spec) == {"c", "h", "hsqc", "ir", "ms"}
    # intensities are parsed and aligned to their peak lists (load-bearing for MS/IR)
    assert spec["intensity"]["ms"] == [0.87, 1.0]
    assert spec["intensity"]["ir"] == [0.12, 0.89]
    assert len(spec["intensity"]["c"]) == len(spec["c"])


def test_nmr_only_prompt_reports_only_available_modalities():
    nmr_only = (
        'Carbon-13 Nuclear Magnetic Resonance {"C-shifts": "10.0,20.0", "Intensities": "1,1"}, '
        'Proton Nuclear Magnetic Resonance {"H-shifts": "1.2,3.4", "Intensities": "1,1"}.'
    )
    spec = parse_prompt_spectra(nmr_only)
    assert spec["c"] == [10.0, 20.0]
    assert spec["h"] == [1.2, 3.4]
    assert spec["hsqc"] == [] and spec["ir"] == [] and spec["ms"] == []
    assert available_modalities(spec) == {"c", "h"}


def test_empty_prompt_is_safe():
    spec = parse_prompt_spectra("")
    assert available_modalities(spec) == set()


# A real QM9s optical prompt (IR + Raman + UV-Vis; NO NMR/MS). Raman shares the
# "Wavenumbers" field name with IR, so section-aware parsing must keep them separate.
QM9S_PROMPT = (
    'Given multiple spectra, they are '
    'Infrared Spectrum {"Wavenumbers": "3494.97,1577.71,768.23", "Intensities": "1.0,0.96,0.59", "Widths": "16.05,15.89,17.44"}, '
    'Raman spectroscopy {"Wavenumbers": "2855.0,2969.0,3624.0", "Intensities": "1.0,0.47,0.36", "Widths": "10.03,4.32,6.49"}, '
    'Ultraviolet-visible spectroscopy {"Energies": "8.32", "Intensities": "1.0", "Widths": "1.28"}. '
    'Please answer strictly in the format ##SMILES: .'
)


def test_parses_qm9s_optical_modalities():
    spec = parse_prompt_spectra(QM9S_PROMPT)
    assert spec["ir"] == [3494.97, 1577.71, 768.23]
    # Raman "Wavenumbers" must NOT be merged into the IR section
    assert spec["raman"] == [2855.0, 2969.0, 3624.0]
    assert spec["uv"] == [8.32]  # UV-Vis energy axis is eV
    assert spec["intensity"]["raman"] == [1.0, 0.47, 0.36]
    assert spec["intensity"]["uv"] == [1.0]
    assert spec["c"] == [] and spec["h"] == [] and spec["ms"] == []
    assert available_modalities(spec) == {"ir", "raman", "uv"}
