"""MSD parquet ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from specrag.chem.annotations import canonicalize_smiles


@dataclass
class MoleculeRecord:
    """One MSD molecule row with normalized top-level metadata."""

    mol_id: int
    smiles: str
    canonical_smiles: str
    molecular_formula: str | None
    spectra: dict[str, dict[str, Any]]
    source_path: str
    row_index: int
    split: str | None = None


def _present(value: Any) -> bool:
    if value is None:
        return False
    try:
        missing = pd.isna(value)
        if not hasattr(missing, "__len__") and bool(missing):
            return False
    except (TypeError, ValueError):
        pass
    return True


def _row_get(row: pd.Series, key: str):
    return row[key] if key in row and _present(row[key]) else None


def _build_spectra(row: pd.Series) -> dict[str, dict[str, Any]]:
    spectra: dict[str, dict[str, Any]] = {}
    if _row_get(row, "h_nmr_peaks") is not None:
        spectra["h_nmr"] = {"peaks": row["h_nmr_peaks"]}
    if _row_get(row, "c_nmr_peaks") is not None:
        spectra["c_nmr"] = {"peaks": row["c_nmr_peaks"]}
    if _row_get(row, "hsqc_nmr_peaks") is not None:
        spectra["hsqc"] = {"peaks": row["hsqc_nmr_peaks"]}
    if _row_get(row, "ir_spectra") is not None:
        spectra["ir"] = {"intensity": row["ir_spectra"]}

    for polarity in ("positive", "negative"):
        frag_col = f"msms_cfmid_fragments_{polarity}"
        fragments = _row_get(row, frag_col)
        for energy in ("10ev", "20ev", "40ev"):
            col = f"msms_cfmid_{polarity}_{energy}"
            if _row_get(row, col) is not None:
                spectra[f"msms_{polarity}_{energy}"] = {
                    "peaks": row[col],
                    "fragments": fragments,
                    "energy": energy,
                    "polarity": polarity,
                }
    for prefix in ("iceberg", "scarf"):
        col = f"msms_{prefix}_positive"
        frag_col = f"msms_{prefix}_fragments_positive"
        if _row_get(row, col) is not None:
            spectra[f"msms_positive_{prefix}"] = {
                "peaks": row[col],
                "fragments": _row_get(row, frag_col),
                "energy": prefix,
                "polarity": "positive",
            }
    return spectra


def iter_msd_records(paths: Iterable[str | Path], limit: int | None = None):
    """Yield stable `MoleculeRecord` objects from one or more MSD parquet shards."""
    mol_id = 0
    for path in sorted(Path(p) for p in paths):
        df = pd.read_parquet(path)
        for row_index, row in df.iterrows():
            smiles = str(row.get("smiles", "")).strip()
            if not smiles:
                continue
            yield MoleculeRecord(
                mol_id=mol_id,
                smiles=smiles,
                canonical_smiles=canonicalize_smiles(smiles),
                molecular_formula=row.get("molecular_formula") if _present(row.get("molecular_formula")) else None,
                spectra=_build_spectra(row),
                source_path=str(path),
                row_index=int(row_index),
            )
            mol_id += 1
            if limit is not None and mol_id >= limit:
                return
