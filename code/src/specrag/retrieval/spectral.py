"""Shared spectral encoders and leakage-safe reference-index utilities.

The public final pipeline imports these primitives to parse multi-modal spectra,
cache train/reference representations, and compute spectral similarities.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from specrag.chem.spectral_match import (
    MODALITY_AXES,
    gaussian_histogram,
    match_hsqc_sets,
    match_shift_sets,
    peak_histogram,
    spectral_entropy_similarity,
)
from specrag.data.spectra_prompt import MODALITIES, available_modalities, parse_prompt_spectra

SMILES_PATTERN = re.compile(r"##SMILES:\s*([^\s]+)")
CACHE_VERSION = "v3"  # v3 adds Raman and UV encodings.
# NMR strongest; IR/Raman vibrational fingerprints; MS weak/false-negative-prone; UV-Vis non-specific -> all below NMR.
DEFAULT_WEIGHTS = {"c": 1.0, "h": 0.6, "hsqc": 1.0, "ir": 0.4, "ms": 0.3, "raman": 0.4, "uv": 0.1}
# sigma for the precise (rerank) Hungarian match per NMR modality
RERANK_SIGMA = {"c": 2.0, "h": 0.3}


def extract_smiles(text: str) -> str:
    match = SMILES_PATTERN.search(text or "")
    return match.group(1) if match else ""


def structure_fingerprint(smiles: str):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    return (
        AllChem.GetMorganFingerprintAsBitVect(molecule, 2, 2048)
        if molecule
        else None
    )


def tanimoto_similarity(first, second) -> float:
    return (
        DataStructs.TanimotoSimilarity(first, second)
        if first is not None and second is not None
        else 0.0
    )


def canonicalize_structure(smiles: str):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(molecule) if molecule else None


def murcko_scaffold(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    try:
        return (
            MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
            if molecule
            else ""
        )
    except Exception:
        return ""


def _unit_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return (
        (vector / norm).astype(np.float32)
        if norm > 0
        else vector.astype(np.float32)
    )


def _sqrt_intensity_weights(intensities, peak_count: int):
    """Return square-root intensity weights aligned with the supplied peaks."""
    weights = np.asarray(intensities, dtype=float)
    if peak_count == 0 or weights.shape[0] != peak_count:
        return None
    return np.sqrt(np.clip(weights, 0.0, None))


def build_spectral_representation(spectra: dict, modality: str) -> np.ndarray:
    """Unit-norm recall histogram for one modality (zeros if absent).

    NMR (c/h/hsqc) is shift-only by convention; IR/MS are intensity-weighted
    (sqrt-transformed) because their peak intensities carry structural information.
    """
    if modality == "c":
        return gaussian_histogram(spectra["c"], "C", dim=128)
    if modality == "h":
        return gaussian_histogram(spectra["h"], "H", dim=128)
    if modality == "hsqc":
        proton_shifts = [peak[0] for peak in spectra["hsqc"]]
        carbon_shifts = [peak[1] for peak in spectra["hsqc"]]
        return _unit_normalize(
            np.concatenate(
                [
                    gaussian_histogram(proton_shifts, "H", dim=64),
                    gaussian_histogram(carbon_shifts, "C", dim=64),
                ]
            )
        )
    lower_bound, upper_bound, bandwidth = MODALITY_AXES[modality]
    peaks = spectra[modality]
    intensity_weights = _sqrt_intensity_weights(
        spectra.get("intensity", {}).get(modality, []), len(peaks)
    )
    return peak_histogram(
        peaks,
        lower_bound,
        upper_bound,
        bandwidth,
        dim=256,
        weights=intensity_weights,
    )


def _prompt_and_response(item: dict) -> tuple[str, str]:
    if "conversations" in item or "messages" in item:
        conversations = item.get("conversations") or item.get("messages") or []
        prompt = conversations[0].get("value", "") if len(conversations) > 0 else ""
        response = conversations[1].get("value", "") if len(conversations) > 1 else ""
        return prompt, response
    return item.get("prompt", ""), item.get("response", "")


def build_reference_database(
    train_file: str | Path,
    ref_limit: int,
    cache_dir: Path,
    tag: str,
):
    train_path = Path(train_file)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / f"ms_{tag}_{CACHE_VERSION}_meta_{ref_limit}.parquet"
    matrix_paths = {
        modality: cache_dir / f"ms_{tag}_{CACHE_VERSION}_{modality}_{ref_limit}.npy"
        for modality in MODALITIES
    }
    if metadata_path.exists() and all(path.exists() for path in matrix_paths.values()):
        reference_metadata = pd.read_parquet(metadata_path)
        print(f"[ref] cache hit: {len(reference_metadata)} refs", flush=True)
        return reference_metadata, {
            modality: np.load(matrix_paths[modality]) for modality in MODALITIES
        }

    try:
        with train_path.open(encoding="utf-8") as handle:
            loaded_records = json.load(handle)
        records = (
            loaded_records[:ref_limit]
            if isinstance(loaded_records, list)
            else [loaded_records]
        )
    except json.JSONDecodeError:  # JSONL (one object per line)
        with train_path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()][
                :ref_limit
            ]
    print(f"[ref] parsing {len(records)} train molecules from {train_path}", flush=True)

    smiles_values: list[str] = []
    scaffold_values: list[str] = []
    carbon_spectra_json: list[str] = []
    proton_spectra_json: list[str] = []
    hsqc_spectra_json: list[str] = []
    mass_spectra_json: list[str] = []
    spectral_representations: dict[str, list] = {
        modality: [] for modality in MODALITIES
    }
    modality_coverage = {modality: 0 for modality in MODALITIES}
    for record_index, item in enumerate(records):
        if not isinstance(item, dict):
            continue
        prompt, response = _prompt_and_response(item)
        spectra = parse_prompt_spectra(prompt)
        if not available_modalities(spectra):
            continue
        canonical_smiles = canonicalize_structure(extract_smiles(response))
        if not canonical_smiles:
            continue
        smiles_values.append(canonical_smiles)
        scaffold_values.append(murcko_scaffold(canonical_smiles))
        carbon_spectra_json.append(
            json.dumps([round(shift, 3) for shift in spectra["c"]])
        )
        proton_spectra_json.append(
            json.dumps([round(shift, 3) for shift in spectra["h"]])
        )
        hsqc_spectra_json.append(
            json.dumps(
                [
                    [round(proton_shift, 3), round(carbon_shift, 3)]
                    for proton_shift, carbon_shift in spectra["hsqc"]
                ]
            )
        )
        mass_intensities = spectra["intensity"]["ms"]
        if len(mass_intensities) != len(spectra["ms"]):
            mass_intensities = [1.0] * len(spectra["ms"])
        mass_spectra_json.append(
            json.dumps(
                [
                    [round(mass_to_charge, 4), round(intensity, 4)]
                    for mass_to_charge, intensity in zip(
                        spectra["ms"], mass_intensities
                    )
                ]
            )
        )
        for modality in MODALITIES:
            spectral_representations[modality].append(
                build_spectral_representation(spectra, modality)
            )
            if spectra[modality]:
                modality_coverage[modality] += 1
        if (record_index + 1) % 20000 == 0:
            print(f"[ref]   {record_index + 1}", flush=True)

    reference_metadata = pd.DataFrame(
        {
            "smiles": smiles_values,
            "scaffold": scaffold_values,
            "c_json": carbon_spectra_json,
            "h_json": proton_spectra_json,
            "hsqc_json": hsqc_spectra_json,
            "ms_json": mass_spectra_json,
        }
    )
    spectral_matrices = {
        modality: np.vstack(spectral_representations[modality]).astype(np.float32)
        for modality in MODALITIES
    }
    reference_metadata.to_parquet(metadata_path)
    for modality in MODALITIES:
        np.save(matrix_paths[modality], spectral_matrices[modality])
    print(
        f"[ref] built {len(smiles_values)} refs | coverage "
        + " ".join(
            f"{modality}={modality_coverage[modality]}" for modality in MODALITIES
        ),
        flush=True,
    )
    return reference_metadata, spectral_matrices


def parse_weights(text: str | None) -> dict:
    if not text:
        return dict(DEFAULT_WEIGHTS)
    w = dict(DEFAULT_WEIGHTS)
    for tok in text.split(","):
        k, _, v = tok.partition("=")
        k = k.strip()
        if k in w and v.strip():
            w[k] = float(v)
    return w


def recall_reference_indices_excluding_query(
    scores: np.ndarray,
    reference_smiles,
    excluded_smiles: str,
    count: int,
) -> list[int]:
    """Return exact descending top indices while excluding one structure."""
    size = len(scores)
    if not size or count <= 0:
        return []
    take = min(size, max(count + 32, 2 * count))
    while True:
        candidates = (
            np.arange(size)
            if take == size
            else np.argpartition(scores, size - take)[size - take :]
        )
        ordered = candidates[np.argsort(-scores[candidates])]
        selected = [
            int(index)
            for index in ordered
            if reference_smiles[int(index)] != excluded_smiles
        ]
        if len(selected) >= count or take == size:
            return selected[:count]
        take = min(size, 2 * take)


def recall_reference_indices(
    scores: np.ndarray,
    excluded: np.ndarray,
    count: int,
) -> list[int]:
    """Return descending top indices after applying a boolean exclusion mask."""
    if scores.ndim != 1 or excluded.shape != scores.shape:
        raise ValueError(
            "scores and excluded must be aligned one-dimensional arrays"
        )
    count = min(count, int(scores.size - np.count_nonzero(excluded)))
    if count <= 0:
        return []
    masked = scores.copy()
    masked[excluded] = -np.inf
    selected = np.argpartition(masked, -count)[-count:]
    return [
        int(index)
        for index in selected[np.argsort(-masked[selected])]
    ]
