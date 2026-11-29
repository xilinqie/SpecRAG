"""Interpretable spectroscopy range heuristics."""

from __future__ import annotations


def _labels(value: float, ranges: list[tuple[str, float, float]]) -> list[str]:
    return [label for label, lo, hi in ranges if lo <= float(value) <= hi]


H_RANGES = [
    ("alkyl_h", 0.0, 1.8),
    ("allylic_or_alpha_h", 1.8, 3.0),
    ("heteroatom_adjacent_h", 3.0, 5.0),
    ("alkene_h", 5.0, 6.5),
    ("aromatic_h", 6.0, 8.5),
    ("aldehyde_h", 9.0, 10.5),
    ("acid_or_broad_h", 10.0, 13.0),
]

C_RANGES = [
    ("alkyl_c", 0.0, 50.0),
    ("heteroatom_adjacent_c", 50.0, 90.0),
    ("alkene_or_aromatic_c", 90.0, 150.0),
    ("carbonyl_c", 160.0, 220.0),
]

IR_RANGES = [
    ("oh_or_nh", 3200.0, 3600.0),
    ("ch_sp3", 2850.0, 3000.0),
    ("ch_sp2", 3000.0, 3100.0),
    ("c_triple_n", 2210.0, 2260.0),
    ("carbonyl", 1650.0, 1800.0),
    ("aromatic_cc", 1450.0, 1600.0),
    ("c_o", 1000.0, 1300.0),
]


def classify_h_shift(position: float | int | None) -> list[str]:
    if position is None:
        return []
    return _labels(float(position), H_RANGES)


def classify_c_shift(position: float | int | None) -> list[str]:
    if position is None:
        return []
    return _labels(float(position), C_RANGES)


def classify_ir_peak(wavenumber: float | int | None) -> list[str]:
    if wavenumber is None:
        return []
    return _labels(float(wavenumber), IR_RANGES)


def classify_hsqc_pair(h_shift: float | int | None, c_shift: float | int | None) -> list[str]:
    """Classify coupled H/C shifts into relation labels."""
    h_labels = set(classify_h_shift(h_shift))
    c_labels = set(classify_c_shift(c_shift))
    labels = []
    if "aromatic_h" in h_labels and "alkene_or_aromatic_c" in c_labels:
        labels.append("aromatic_ch_relation")
    if "alkyl_h" in h_labels and "alkyl_c" in c_labels:
        labels.append("alkyl_ch_relation")
    if "heteroatom_adjacent_h" in h_labels and "heteroatom_adjacent_c" in c_labels:
        labels.append("heteroatom_adjacent_ch_relation")
    if "alkene_h" in h_labels and "alkene_or_aromatic_c" in c_labels:
        labels.append("alkene_ch_relation")
    return labels or ["unknown_hc_relation"]
