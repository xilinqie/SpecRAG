"""Prepare a unified RAG registry from SpectraLLM-style JSONL inputs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.chem.annotations import canonicalize_smiles
from specrag.io import dumps_json, loads_json, write_json


SPLIT_ALIASES = {
    "train": "train",
    "trainval": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "fulltest": "test",
    "reference": "train",
    "ref": "train",
}


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _parse_input_spec(spec: str, default_split: str) -> tuple[Path, str]:
    if "=" in spec:
        path_text, split_text = spec.rsplit("=", 1)
        split = _normalise_split(split_text)
        return Path(path_text), split
    return Path(spec), _infer_split(Path(spec), default_split)


def _normalise_split(split: str) -> str:
    key = str(split or "").strip().lower()
    if key not in SPLIT_ALIASES:
        raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(SPLIT_ALIASES)}")
    return SPLIT_ALIASES[key]


def _infer_split(path: Path, default_split: str) -> str:
    text = path.as_posix().lower()
    for key in ("trainval", "fulltest", "validation", "valid", "train", "test", "val"):
        if key in text:
            return _normalise_split(key)
    return _normalise_split(default_split)


def _numbers(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        chunks = value.replace(";", ",").split(",")
    elif isinstance(value, (list, tuple)):
        chunks = value
    else:
        chunks = [value]
    numbers: list[float] = []
    for item in chunks:
        try:
            if isinstance(item, str) and not item.strip():
                continue
            numbers.append(float(item))
        except (TypeError, ValueError):
            continue
    return numbers


def _paired_peaks(positions: list[float], intensities: list[float]) -> list[list[float]]:
    peaks = []
    for index, position in enumerate(positions):
        intensity = intensities[index] if index < len(intensities) else 1.0
        peaks.append([position, intensity])
    return peaks


def _peak_dicts(positions: list[float], intensities: list[float], position_key: str) -> list[dict[str, float]]:
    peaks = []
    for index, position in enumerate(positions):
        intensity = intensities[index] if index < len(intensities) else 1.0
        peaks.append({position_key: position, "intensity": intensity})
    return peaks


def _normalise_modality(modality: str) -> str:
    key = str(modality or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "ms": "msms",
        "ms2": "msms",
        "msms": "msms",
        "mass_spectrum": "msms",
        "cnmr": "c_nmr",
        "c_nmr": "c_nmr",
        "13c_nmr": "c_nmr",
        "13c": "c_nmr",
        "hnmr": "h_nmr",
        "h_nmr": "h_nmr",
        "1h_nmr": "h_nmr",
        "1h": "h_nmr",
        "hsqc": "hsqc",
        "ir": "ir",
        "infrared": "ir",
        "raman": "raman",
        "uv": "uv",
        "uv_vis": "uv",
    }
    return mapping.get(key, key)


def _normalise_spectrum_entry(entry: dict[str, Any], metadata: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    modality = _normalise_modality(str(entry.get("modality", "")))
    payload = entry.get("payload") or {}
    if not isinstance(payload, dict):
        return None

    if modality == "msms":
        mzs = _numbers(payload.get("mzs", payload.get("m/z", payload.get("mz"))))
        intensities = _numbers(payload.get("intensities", payload.get("Intensities")))
        return "msms", {
            "peaks": _paired_peaks(mzs, intensities),
            "energy": metadata.get("collision_energy"),
            "polarity": metadata.get("ion_mode"),
        }

    if modality == "c_nmr":
        shifts = _numbers(payload.get("C-shifts", payload.get("shifts", payload.get("peaks"))))
        intensities = _numbers(payload.get("Intensities", payload.get("intensities")))
        return "c_nmr", {"peaks": _peak_dicts(shifts, intensities, "delta (ppm)")}

    if modality == "h_nmr":
        shifts = _numbers(payload.get("H-shifts", payload.get("shifts", payload.get("peaks"))))
        intensities = _numbers(payload.get("Intensities", payload.get("intensities")))
        return "h_nmr", {"peaks": _peak_dicts(shifts, intensities, "centroid")}

    if modality == "hsqc":
        h_shifts = _numbers(payload.get("H-shifts", payload.get("1H-shifts")))
        c_shifts = _numbers(payload.get("C-shifts", payload.get("13C-shifts")))
        intensities = _numbers(payload.get("Intensities", payload.get("intensities")))
        peaks = []
        for index, (h_shift, c_shift) in enumerate(zip(h_shifts, c_shifts)):
            intensity = intensities[index] if index < len(intensities) else 1.0
            peaks.append({"1H_centroid": h_shift, "13C_centroid": c_shift, "intensity": intensity})
        return "hsqc", {"peaks": peaks}

    if modality == "ir":
        wavenumbers = _numbers(payload.get("Wavenumbers", payload.get("wavenumbers")))
        intensities = _numbers(payload.get("Intensities", payload.get("intensities")))
        if wavenumbers:
            return "ir", {"peaks": _peak_dicts(wavenumbers, intensities, "position")}
        return "ir", {"intensity": _numbers(payload.get("intensity", payload.get("spectrum")))}

    if modality in {"raman", "uv"}:
        return modality, payload

    return None


def normalise_spectra(entries: Any, metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    spectra: dict[str, dict[str, Any]] = {}
    if not isinstance(entries, list):
        return spectra
    counts: Counter[str] = Counter()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        normalised = _normalise_spectrum_entry(entry, metadata)
        if normalised is None:
            continue
        key, payload = normalised
        counts[key] += 1
        store_key = key if counts[key] == 1 else f"{key}_{counts[key]}"
        spectra[store_key] = payload
    return spectra


def _formula_from_metadata(metadata: dict[str, Any]) -> str | None:
    for key in ("molecular_formula", "formula"):
        value = metadata.get(key)
        if value:
            return str(value)
    return None


def _merge_spectra(existing_json: str, incoming_json: str) -> str:
    existing = loads_json(existing_json) or {}
    incoming = loads_json(incoming_json) or {}
    if not isinstance(existing, dict) or not isinstance(incoming, dict):
        return existing_json
    for key, payload in incoming.items():
        store_key = key
        if store_key in existing:
            suffix = 2
            while f"{key}_{suffix}" in existing:
                suffix += 1
            store_key = f"{key}_{suffix}"
        existing[store_key] = payload
    return dumps_json(existing)


def _refresh_available_modalities(row: dict[str, Any]) -> None:
    spectra = loads_json(row.get("spectra_json", "{}")) or {}
    row["available_modalities"] = ",".join(sorted(spectra)) if isinstance(spectra, dict) else ""


def _merge_rows(rows: list[dict[str, Any]], merge_by: str) -> list[dict[str, Any]]:
    if merge_by == "none":
        return rows
    if merge_by not in {"sample_id", "canonical_smiles"}:
        raise ValueError("merge_by must be one of: none, sample_id, canonical_smiles")

    merged: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        if merge_by == "sample_id":
            key = (str(row["sample_id"]), str(row["split"]))
        else:
            key = (str(row["dataset"]), str(row["canonical_smiles"]), str(row["split"]))
        existing = merged.get(key)
        if existing is None:
            merged[key] = dict(row)
            continue
        existing["spectra_json"] = _merge_spectra(existing["spectra_json"], row["spectra_json"])
        _refresh_available_modalities(existing)
        existing["source_path"] = ";".join(sorted(set(str(existing["source_path"]).split(";") + [str(row["source_path"])])))
        existing["source"] = ";".join(sorted(set(filter(None, str(existing.get("source", "")).split(";") + [str(row.get("source", ""))]))))
        existing["sample_id"] = ";".join(sorted(set(str(existing["sample_id"]).split(";") + [str(row["sample_id"])])))

    result = list(merged.values())
    for mol_id, row in enumerate(result):
        row["mol_id"] = mol_id
    return result


def build_registry_rows(input_specs: list[str], default_split: str, merge_by: str = "none") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    skipped = 0

    for spec in input_specs:
        path, split = _parse_input_spec(spec, default_split)
        for row_index, obj in enumerate(_read_jsonl(path)):
            smiles = str(obj.get("smiles") or "").strip()
            if not smiles:
                skipped += 1
                continue
            metadata = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            spectra = normalise_spectra(obj.get("spectra"), metadata)
            canonical = canonicalize_smiles(smiles)
            mol_id = len(rows)
            dataset = str(obj.get("dataset") or path.parent.name)
            for modality in spectra:
                modality_counts[modality] += 1
            source_counts[dataset] += 1
            split_counts[split] += 1
            rows.append(
                {
                    "mol_id": mol_id,
                    "sample_id": str(obj.get("sample_id") or f"{path.name}:{row_index}"),
                    "dataset": dataset,
                    "smiles": smiles,
                    "canonical_smiles": canonical,
                    "molecular_formula": _formula_from_metadata(metadata),
                    "source_path": str(path),
                    "source": str(obj.get("source") or ""),
                    "row_index": row_index,
                    "split": split,
                    "available_modalities": ",".join(sorted(spectra)),
                    "spectra_json": dumps_json(spectra),
                    "metadata_json": dumps_json(metadata),
                }
            )

    n_before_merge = len(rows)
    rows = _merge_rows(rows, merge_by)
    modality_counts = Counter()
    split_counts = Counter()
    source_counts = Counter()
    for row in rows:
        split_counts[str(row["split"])] += 1
        source_counts[str(row["dataset"])] += 1
        spectra = loads_json(row.get("spectra_json", "{}")) or {}
        if isinstance(spectra, dict):
            for modality in spectra:
                modality_counts[modality] += 1

    summary = {
        "n_records": len(rows),
        "n_records_before_merge": n_before_merge,
        "merge_by": merge_by,
        "skipped_records": skipped,
        "split_counts": dict(split_counts),
        "dataset_counts": dict(source_counts),
        "modality_counts": dict(modality_counts),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="JSONL path, optionally suffixed with =train|val|test|trainval.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--default-split", default="train")
    parser.add_argument("--merge-by", choices=["none", "sample_id", "canonical_smiles"], default="none")
    args = parser.parse_args()

    rows, summary = build_registry_rows(args.input, args.default_split, merge_by=args.merge_by)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output)
    write_json(output.with_suffix(".summary.json"), summary)


if __name__ == "__main__":
    main()
