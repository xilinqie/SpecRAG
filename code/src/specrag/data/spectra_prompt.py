"""Parse SpectraLLM-format prompts into per-modality peak lists.

The canonical SpectraLLM prompt renders each modality as
``<Section Label> {"<field>": "v1,v2,...", ...}`` joined by commas, e.g.::

    Carbon-13 Nuclear Magnetic Resonance {"C-shifts": "139.2,47.1", "Intensities": "..."},
    Proton Nuclear Magnetic Resonance {"H-shifts": "9.3,6.5", "Intensities": "..."},
    Heteronuclear Single Quantum Coherence {"H-shifts": "4.5,7.3", "C-shifts": "33.7,128.8", ...},
    Infrared Spectrum {"Wavenumbers": "3713.8,...", ...},
    Raman spectroscopy {"Wavenumbers": "2855.0,...", ...},
    Ultraviolet-visible spectroscopy {"Energies": "8.32", ...},   # Energies in eV
    Mass spectrum data {"mzs": "65.0,91.1", ...}

Parsing must be **section-aware**: ``"C-shifts"`` and ``"H-shifts"`` each appear in
two sections (the 1D NMR section and the HSQC section), so a global regex would
conflate them. We first isolate each section by its unique label, then read the
fields inside that section's braces.

The same parser serves both query prompts (from a predictions JSONL) and reference
prompts (from a SpectraLLM train file), which keeps the two sides' retrieval
encodings consistent.
"""

from __future__ import annotations

import re

# modality key -> (section-label regex capturing the braced body, fields to read)
_SECTION: dict[str, re.Pattern] = {
    "c": re.compile(r"Carbon-13 Nuclear Magnetic Resonance\s*\{([^}]*)\}"),
    "h": re.compile(r"Proton Nuclear Magnetic Resonance\s*\{([^}]*)\}"),
    "hsqc": re.compile(r"Heteronuclear Single Quantum Coherence\s*\{([^}]*)\}"),
    "ir": re.compile(r"Infrared Spectrum\s*\{([^}]*)\}"),
    "ms": re.compile(r"Mass spectrum data\s*\{([^}]*)\}"),
    "raman": re.compile(r"Raman spectroscopy\s*\{([^}]*)\}"),
    "uv": re.compile(r"Ultraviolet-visible spectroscopy\s*\{([^}]*)\}"),
}

_FIELD_RE: dict[str, re.Pattern] = {
    name: re.compile(r'"%s":\s*"([^"]*)"' % re.escape(name))
    for name in ("C-shifts", "H-shifts", "Wavenumbers", "Energies", "mzs", "Intensities")
}

MODALITIES = ("c", "h", "hsqc", "ir", "ms", "raman", "uv")


def _parse_floats(text: str) -> list[float]:
    values: list[float] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            pass
    return values


def _parse_field(block: str, name: str) -> list[float]:
    match = _FIELD_RE[name].search(block)
    return _parse_floats(match.group(1)) if match else []


def parse_prompt_spectra(prompt: str) -> dict:
    """Extract per-modality peaks (and intensities) from a SpectraLLM prompt.

    Returns a dict with keys ``c``, ``h``, ``ir``, ``ms``, ``raman``, ``uv`` (lists of
    floats) and ``hsqc`` (list of ``(h_shift, c_shift)`` pairs), plus ``intensity`` — a parallel
    dict ``{modality: [...]}`` holding each modality's peak intensities aligned to its
    peak list (empty when absent). Intensities matter for MS/IR similarity and must not
    be discarded; NMR matching is shift-only by convention so its intensities are parsed
    but typically unused. Missing modalities map to empty lists; MS may appear in several
    sections (energies/polarities) — peaks and intensities are concatenated in order.
    """
    prompt = prompt or ""
    spectra: dict = {modality: [] for modality in MODALITIES}
    intensities: dict[str, list] = {modality: [] for modality in MODALITIES}

    match = _SECTION["c"].search(prompt)
    if match:
        spectra["c"] = _parse_field(match.group(1), "C-shifts")
        intensities["c"] = _parse_field(match.group(1), "Intensities")

    match = _SECTION["h"].search(prompt)
    if match:
        spectra["h"] = _parse_field(match.group(1), "H-shifts")
        intensities["h"] = _parse_field(match.group(1), "Intensities")

    match = _SECTION["hsqc"].search(prompt)
    if match:
        proton_shifts = _parse_field(match.group(1), "H-shifts")
        carbon_shifts = _parse_field(match.group(1), "C-shifts")
        spectra["hsqc"] = list(zip(proton_shifts, carbon_shifts))
        intensities["hsqc"] = _parse_field(match.group(1), "Intensities")

    match = _SECTION["ir"].search(prompt)
    if match:
        spectra["ir"] = _parse_field(match.group(1), "Wavenumbers")
        intensities["ir"] = _parse_field(match.group(1), "Intensities")

    match = _SECTION["raman"].search(prompt)
    if match:
        spectra["raman"] = _parse_field(match.group(1), "Wavenumbers")
        intensities["raman"] = _parse_field(match.group(1), "Intensities")

    match = _SECTION["uv"].search(prompt)
    if match:
        spectra["uv"] = _parse_field(match.group(1), "Energies")
        intensities["uv"] = _parse_field(match.group(1), "Intensities")

    mass_to_charge_values: list[float] = []
    mass_intensities: list[float] = []
    for block in _SECTION["ms"].findall(prompt):
        mass_to_charge = _parse_field(block, "mzs")
        block_intensities = _parse_field(block, "Intensities")
        mass_to_charge_values.extend(mass_to_charge)
        mass_intensities.extend(
            block_intensities
            if len(block_intensities) == len(mass_to_charge)
            else [1.0] * len(mass_to_charge)
        )
    spectra["ms"] = mass_to_charge_values
    intensities["ms"] = mass_intensities

    spectra["intensity"] = intensities
    return spectra


def available_modalities(spectra: dict[str, list]) -> set[str]:
    """Modalities with at least one peak in ``spectra``."""
    return {modality for modality in MODALITIES if spectra.get(modality)}
