"""SpectraLLM-compatible prompt rendering."""

from __future__ import annotations

import json

from specrag.data.peaks import (
    extract_ir_peaks,
    normalize_c_nmr_peaks,
    normalize_h_nmr_peaks,
    normalize_hsqc_peaks,
    normalize_msms_peaks,
)


ANSWER_SCHEMA = "Please answer strictly in the format ##SMILES: ."


def _joined(values):
    return ",".join(str(round(float(v), 2)) for v in values)


def render_spectra_text(spectra: dict) -> str:
    """Render spectra in the language style used by SpectraLLM preprocessing."""
    sections = []
    if "c_nmr" in spectra:
        peaks = normalize_c_nmr_peaks(spectra["c_nmr"].get("peaks"))
        sections.append(
            "Carbon-13 Nuclear Magnetic Resonance "
            + json.dumps({"C-shifts": _joined([p.position for p in peaks]), "Intensities": _joined([p.intensity or 1 for p in peaks])})
        )
    if "h_nmr" in spectra:
        peaks = normalize_h_nmr_peaks(spectra["h_nmr"].get("peaks"))
        sections.append(
            "Proton Nuclear Magnetic Resonance "
            + json.dumps({"H-shifts": _joined([p.position for p in peaks]), "Intensities": _joined([p.intensity or 1 for p in peaks])})
        )
    if "hsqc" in spectra:
        peaks = normalize_hsqc_peaks(spectra["hsqc"].get("peaks"))
        sections.append(
            "Heteronuclear Single Quantum Coherence "
            + json.dumps({"H-shifts": _joined([p.position for p in peaks]), "C-shifts": _joined([p.paired_position for p in peaks]), "Intensities": _joined([p.intensity or 1 for p in peaks])})
        )
    if "ir" in spectra:
        payload = spectra["ir"]
        peaks = []
        if "peaks" in payload:
            peaks = payload["peaks"]
            positions = [p["position"] for p in peaks]
            intensities = [p.get("intensity", 1) for p in peaks]
        else:
            ir_peaks = extract_ir_peaks(payload.get("intensity"))
            positions = [p.position for p in ir_peaks]
            intensities = [p.intensity or 1 for p in ir_peaks]
        sections.append("Infrared Spectrum " + json.dumps({"Wavenumbers": _joined(positions), "Intensities": _joined(intensities)}))
    for key, payload in spectra.items():
        if key.startswith("msms"):
            peaks = normalize_msms_peaks(payload.get("peaks"), payload.get("fragments"), payload.get("energy"), payload.get("polarity"))
            sections.append("Mass spectrum data " + json.dumps({"mzs": _joined([p.position for p in peaks]), "Intensities": _joined([p.intensity or 1 for p in peaks])}))
    return ", ".join(section for section in sections if section) or "(No spectral data available)"


def build_spectrallm_prompt(
    spectra: dict,
    evidence_text: str | None = None,
) -> str:
    """Build the final hierarchical-evidence prompt."""
    body = (
        "Given multiple spectra, they are "
        + render_spectra_text(spectra)
        + ". All of these spectra are determined by the same compound. "
        "Based on the information provided by these spectra, predict which compound the spectra correspond to and give the SMILES of that compound."
    )
    if evidence_text:
        body += "\n\n" + evidence_text
    return body + "\n\n" + ANSWER_SCHEMA


def build_system_prompt() -> str:
    return (
        "You are a chemist. Given the description of spectras extracted from a compound, "
        "you are skilled at analyzing these spectra to infer fragments or functional groups, "
        "then combining that information to deduce the SMILES of the compound."
    )
