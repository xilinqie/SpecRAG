"""Leakage-safe train/validation/test split assignment."""

from __future__ import annotations

import random
from typing import Iterable

import pandas as pd

from specrag.data.msd import MoleculeRecord


def assign_splits(
    records: Iterable[MoleculeRecord],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> pd.DataFrame:
    """Assign splits by canonical SMILES group."""
    records = list(records)
    groups = sorted({record.canonical_smiles for record in records})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    train_end = int(n * ratios[0])
    val_end = train_end + int(n * ratios[1])
    split_by_smiles = {}
    for i, smiles in enumerate(groups):
        if i < train_end or n < 3:
            split = "train"
        elif i < val_end:
            split = "val"
        else:
            split = "test"
        split_by_smiles[smiles] = split
    return pd.DataFrame(
        [
            {
                "mol_id": record.mol_id,
                "smiles": record.smiles,
                "canonical_smiles": record.canonical_smiles,
                "molecular_formula": record.molecular_formula,
                "source_path": record.source_path,
                "row_index": record.row_index,
                "split": split_by_smiles[record.canonical_smiles],
            }
            for record in records
        ]
    )
