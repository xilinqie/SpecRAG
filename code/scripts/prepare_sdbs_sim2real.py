#!/usr/bin/env python3
"""Prepare leakage-auditable SDBS prompts for the sim-to-real experiment.

The seven output files contain the same compounds and preserve their source-line
order. SDBS IR values are transmittance samples on the implicit 4000 -> 400
cm^-1 grid, so they are inverted to absorption before applying the same peak
extraction rule used by SpectraLLM for MSD (normalized prominence 0.03).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.signal import find_peaks


SYSTEM_MULTI = (
    "You are a chemist. Given the description of spectras extracted from a compound, "
    "you are skilled at analyzing these spectra to infer whether the compound contains certain "
    "fragments or functional groups, and then combining those information to deduce which compound "
    "these spectra correspond to, and accurately provide the SMILES of the compound."
)
SYSTEM_SINGLE = (
    "You are a chemist. Given the description of spectras extracted from a compound, "
    "you are skilled at analyzing this spectra to infer whether the compound contains certain "
    "fragments or functional groups, and then combining information to deduce which compound "
    "this spectra correspond to, and accurately provide the SMILES of the compound."
)
ANSWER = "Please answer strictly in the format ##SMILES: ."
MARKERS = ("1HNMR", "13CNMR", "IR", "MS")
OUTPUT_MODALITIES = {
    "nmr": ("1H", "13C"),
    "ir": ("IR",),
    "ms": ("MS",),
    "nmr_ir": ("1H", "13C", "IR"),
    "nmr_ms": ("1H", "13C", "MS"),
    "ir_ms": ("IR", "MS"),
    "all": ("1H", "13C", "IR", "MS"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv(values: list[float], precision: int = 2) -> str:
    return ",".join(str(round(float(value), precision)) for value in values)


def parse_segments(line: str) -> dict[str, list[float]]:
    tokens = line.strip().split()
    positions = [(tokens.index(marker), marker) for marker in MARKERS if marker in tokens]
    positions.sort()
    segments: dict[str, list[float]] = {}
    for offset, (start, marker) in enumerate(positions):
        stop = positions[offset + 1][0] if offset + 1 < len(positions) else len(tokens)
        segments[marker] = [float(value) for value in tokens[start + 1 : stop]]
    return segments


def canonical_target(tokenized_smiles: str, source_line: int) -> str:
    raw = tokenized_smiles.replace(" ", "").strip()
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError(f"invalid target SMILES at source line {source_line}: {raw}")
    return Chem.MolToSmiles(mol)


def nmr_sections(segments: dict[str, list[float]]) -> list[str]:
    sections = []
    carbon = segments.get("13CNMR", [])
    proton = segments.get("1HNMR", [])
    if carbon:
        sections.append(
            "Carbon-13 Nuclear Magnetic Resonance "
            + json.dumps({"C-shifts": csv(carbon)}, separators=(",", ": "))
        )
    if proton:
        sections.append(
            "Proton Nuclear Magnetic Resonance "
            + json.dumps({"H-shifts": csv(proton)}, separators=(",", ": "))
        )
    return sections


def ir_section(transmittance: list[float]) -> tuple[str, int]:
    if len(transmittance) != 400:
        raise ValueError(f"expected 400 SDBS IR points, found {len(transmittance)}")
    values = np.asarray(transmittance, dtype=float)
    absorption = np.nanmax(values) - values
    maximum = float(np.nanmax(absorption))
    if maximum <= 0:
        raise ValueError("constant SDBS IR trace")
    absorption /= maximum
    axis = np.linspace(4000.0, 400.0, len(absorption))
    peak_indices, _ = find_peaks(absorption, prominence=0.03)
    peak_indices = np.asarray([idx for idx in peak_indices if absorption[idx] >= 0.1], dtype=int)
    if not len(peak_indices):
        peak_indices = np.asarray([int(np.argmax(absorption))], dtype=int)
    payload = {
        "Wavenumbers": csv(axis[peak_indices].tolist()),
        "Intensities": csv(absorption[peak_indices].tolist()),
    }
    return "Infrared Spectrum " + json.dumps(payload, separators=(",", ": ")), len(peak_indices)


def ms_section(flat_values: list[float]) -> tuple[str, int]:
    if not flat_values or len(flat_values) % 2:
        raise ValueError(f"SDBS MS values must be non-empty m/z-intensity pairs, found {len(flat_values)}")
    mzs = np.asarray(flat_values[0::2], dtype=float)
    intensities = np.asarray(flat_values[1::2], dtype=float)
    maximum = float(np.nanmax(intensities))
    if maximum <= 0:
        raise ValueError("non-positive SDBS MS intensities")
    intensities /= maximum
    keep = intensities >= 0.1
    if not np.any(keep):
        keep[int(np.argmax(intensities))] = True
    payload = {
        "mzs": csv(mzs[keep].tolist()),
        "Intensities": csv(intensities[keep].tolist()),
    }
    return "Mass spectrum data " + json.dumps(payload, separators=(",", ": ")), int(np.sum(keep))


def single_prompt(section: str) -> str:
    return (
        f"Given {section}, the spectra data includes the measured peak positions and corresponding "
        f"relative intensities. Based on the information provided, predict which compound the spectra "
        f"correspond to and give the SMILES of that compound. {ANSWER}"
    )


def multi_prompt(sections: list[str]) -> str:
    return (
        "Given multiple spectra, they are "
        + ", ".join(sections)
        + ". All of these spectra are determined by the same compound,  with the wavenumber postions "
        "in reciprocal centimeters as Wavenumbers, the energy postions in eV as Energies and corresponding "
        "intensities as Intensities. Based on the information provided by these spectra, predict which "
        f"compound the spectra correspond to and give the SMILES of that compound. {ANSWER}"
    )


def make_record(source_line: int, system: str, prompt: str, smiles: str, modalities: list[str]) -> dict:
    return {
        "sample_id": f"sdbs-test-{source_line:04d}",
        "source_line": source_line,
        "modalities": modalities,
        "system": system,
        "prompt": prompt,
        "response": f"##SMILES: {smiles}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--tgt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    src_lines = args.src.read_text(encoding="utf-8").splitlines()
    tgt_lines = args.tgt.read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        raise ValueError(f"source/target count mismatch: {len(src_lines)} != {len(tgt_lines)}")

    outputs: dict[str, list[dict]] = {name: [] for name in OUTPUT_MODALITIES}
    omitted: list[dict] = []
    ir_peak_counts: list[int] = []
    ms_peak_counts: list[int] = []
    for source_line, (source, target) in enumerate(zip(src_lines, tgt_lines), start=1):
        segments = parse_segments(source)
        missing = [marker for marker in MARKERS if not segments.get(marker)]
        if missing:
            omitted.append({"source_line": source_line, "missing": missing})
            continue
        smiles = canonical_target(target, source_line)
        nmr = nmr_sections(segments)
        ir, n_ir = ir_section(segments["IR"])
        ms, n_ms = ms_section(segments["MS"])
        ir_peak_counts.append(n_ir)
        ms_peak_counts.append(n_ms)
        sections = {
            "nmr": nmr,
            "ir": [ir],
            "ms": [ms],
            "nmr_ir": [*nmr, ir],
            "nmr_ms": [*nmr, ms],
            "ir_ms": [ir, ms],
            "all": [*nmr, ir, ms],
        }
        for name, selected_sections in sections.items():
            system = SYSTEM_SINGLE if name in {"ir", "ms"} else SYSTEM_MULTI
            prompt = (
                single_prompt(selected_sections[0])
                if name in {"ir", "ms"}
                else multi_prompt(selected_sections)
            )
            outputs[name].append(
                make_record(source_line, system, prompt, smiles, list(OUTPUT_MODALITIES[name]))
            )

    counts = {name: len(rows) for name, rows in outputs.items()}
    if len(set(counts.values())) != 1 or next(iter(counts.values()), 0) != 928:
        raise ValueError(f"expected four aligned 928-row outputs, found {counts}")
    sample_orders = [[row["sample_id"] for row in rows] for rows in outputs.values()]
    if any(order != sample_orders[0] for order in sample_orders[1:]):
        raise ValueError("output sample orders are not identical")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for name, rows in outputs.items():
        path = args.output_dir / f"sdbs_{name}_928.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        output_hashes[path.name] = sha256(path)

    manifest = {
        "dataset": "SDBS test",
        "source_count": len(src_lines),
        "aligned_count": 928,
        "selection_rule": "intersection of non-empty 1HNMR, 13CNMR, IR, and MS on the original test order",
        "omitted": omitted,
        "input_sha256": {args.src.name: sha256(args.src), args.tgt.name: sha256(args.tgt)},
        "output_sha256": output_hashes,
        "output_modalities": {name: list(modalities) for name, modalities in OUTPUT_MODALITIES.items()},
        "ir_preprocessing": {
            "input": "400-point transmittance",
            "axis_cm-1": "linear 4000 to 400, inclusive",
            "transform": "max(transmittance) - transmittance; normalize maximum to 1",
            "peak_rule": "scipy.signal.find_peaks(prominence=0.03); retain normalized intensity >= 0.1",
            "retained_peak_count": {
                "min": min(ir_peak_counts),
                "median": float(np.median(ir_peak_counts)),
                "max": max(ir_peak_counts),
            },
        },
        "ms_preprocessing": {
            "input": "alternating m/z and relative-intensity pairs",
            "transform": "normalize maximum intensity to 1; retain normalized intensity >= 0.1",
            "retained_peak_count": {
                "min": min(ms_peak_counts),
                "median": float(np.median(ms_peak_counts)),
                "max": max(ms_peak_counts),
            },
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
