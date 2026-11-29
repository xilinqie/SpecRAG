"""Peak normalization for MSD-style spectral payloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import find_peaks, peak_widths


@dataclass
class PeakObservation:
    """A normalized one- or two-dimensional spectral observation."""

    modality: str
    position: float | None = None
    paired_position: float | None = None
    intensity: float | None = None
    width: float | None = None
    source_column: str = ""
    energy: str | None = None
    fragment: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "position": self.position,
            "paired_position": self.paired_position,
            "intensity": self.intensity,
            "width": self.width,
            "source_column": self.source_column,
            "energy": self.energy,
            "fragment": self.fragment,
            "metadata": dict(self.metadata),
        }


def _iter_items(raw: Any):
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        return list(raw.tolist())
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, str) and not value.strip():
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _row_meta(row_index: int | None) -> dict[str, Any]:
    return {"row_index": row_index} if row_index is not None else {}


def normalize_h_nmr_peaks(raw: Any, row_index: int | None = None) -> list[PeakObservation]:
    """Normalize MSD 1H NMR peak dictionaries."""
    peaks = []
    for item in _iter_items(raw):
        if not isinstance(item, dict):
            continue
        position = _number(item.get("centroid", item.get("delta")))
        if position is None:
            continue
        range_max = _number(item.get("rangeMax"))
        range_min = _number(item.get("rangeMin"))
        width = abs(range_max - range_min) if range_max is not None and range_min is not None else None
        meta = _row_meta(row_index)
        for key in ("category", "j_values", "delta", "rangeMax", "rangeMin"):
            if key in item:
                meta[key] = item[key]
        peaks.append(
            PeakObservation(
                modality="h_nmr",
                position=position,
                intensity=_number(item.get("nH", item.get("intensity"))),
                width=width,
                source_column="h_nmr_peaks",
                metadata=meta,
            )
        )
    return peaks


def normalize_c_nmr_peaks(raw: Any, row_index: int | None = None) -> list[PeakObservation]:
    """Normalize MSD 13C NMR peak dictionaries."""
    peaks = []
    for item in _iter_items(raw):
        if not isinstance(item, dict):
            continue
        position = _number(item.get("delta (ppm)", item.get("delta", item.get("centroid"))))
        if position is None:
            continue
        peaks.append(
            PeakObservation(
                modality="c_nmr",
                position=position,
                intensity=_number(item.get("intensity", item.get("integral"))),
                width=_number(item.get("width (ppm)", item.get("width"))),
                source_column="c_nmr_peaks",
                metadata=_row_meta(row_index),
            )
        )
    return peaks


def normalize_hsqc_peaks(raw: Any, row_index: int | None = None) -> list[PeakObservation]:
    """Normalize MSD HSQC peak dictionaries to H/C pairs."""
    peaks = []
    for item in _iter_items(raw):
        if not isinstance(item, dict):
            continue
        h = _number(item.get("1H_centroid"))
        c = _number(item.get("13C_centroid"))
        if h is None:
            h_min = _number(item.get("1H_min"))
            h_max = _number(item.get("1H_max"))
            if h_min is not None and h_max is not None:
                h = (h_min + h_max) / 2
        if c is None:
            c_min = _number(item.get("13C_min"))
            c_max = _number(item.get("13C_max"))
            if c_min is not None and c_max is not None:
                c = (c_min + c_max) / 2
        if h is None or c is None:
            continue
        peaks.append(
            PeakObservation(
                modality="hsqc",
                position=h,
                paired_position=c,
                intensity=_number(item.get("nH", item.get("intensity"))),
                source_column="hsqc_nmr_peaks",
                metadata=_row_meta(row_index),
            )
        )
    return peaks


def _fragment_lookup(fragments: Any) -> dict[float, str]:
    lookup = {}
    for item in _iter_items(fragments):
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            mz = _number(item[0])
            if mz is not None:
                lookup[round(mz, 4)] = str(item[1])
    return lookup


def normalize_msms_peaks(
    raw: Any,
    fragments: Any = None,
    energy: str | None = None,
    polarity: str | None = None,
    row_index: int | None = None,
) -> list[PeakObservation]:
    """Normalize MS/MS peak arrays and attach fragment annotations when present."""
    frag_by_mz = _fragment_lookup(fragments)
    peaks = []
    for item in _iter_items(raw):
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        mz = _number(item[0])
        intensity = _number(item[1])
        if mz is None:
            continue
        fragment = frag_by_mz.get(round(mz, 4))
        peaks.append(
            PeakObservation(
                modality="msms",
                position=mz,
                intensity=intensity,
                source_column="msms",
                energy=energy,
                fragment=fragment,
                metadata={**_row_meta(row_index), "energy": energy, "polarity": polarity},
            )
        )
    return peaks


def extract_ir_peaks(
    intensity: Any,
    wavenumber_hi: float = 4000.0,
    wavenumber_lo: float = 400.0,
    prominence: float = 0.03,
    row_index: int | None = None,
) -> list[PeakObservation]:
    """Extract IR peak positions from a dense spectrum."""
    values = np.asarray(intensity if intensity is not None else [], dtype=float).reshape(-1)
    if values.size == 0 or np.allclose(values, 0):
        return []
    values = values - np.nanmin(values)
    max_val = np.nanmax(values)
    if max_val > 0:
        values = values / max_val
    axis = np.linspace(wavenumber_hi, wavenumber_lo, values.size)
    peak_idx, _ = find_peaks(values, prominence=prominence)
    if peak_idx.size == 0:
        return []
    widths = peak_widths(values, peak_idx, rel_height=0.5)
    peaks = []
    for i, idx in enumerate(peak_idx):
        left = np.interp(widths[2][i], np.arange(values.size), axis)
        right = np.interp(widths[3][i], np.arange(values.size), axis)
        peaks.append(
            PeakObservation(
                modality="ir",
                position=float(axis[idx]),
                intensity=float(values[idx]),
                width=abs(float(right - left)),
                source_column="ir_spectra",
                metadata=_row_meta(row_index),
            )
        )
    return peaks
