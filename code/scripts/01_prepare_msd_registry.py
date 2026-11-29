"""Prepare a leakage-safe MSD registry from parquet shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.data.msd import iter_msd_records
from specrag.data.splits import assign_splits
from specrag.io import dumps_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    paths = sorted(input_root.glob("aligned_chunk_*.parquet"))
    if not paths and input_root.is_file():
        paths = [input_root]
    records = list(iter_msd_records(paths, limit=args.limit))
    frame = assign_splits(records, seed=args.seed)
    spectra_by_mol_id = {record.mol_id: dumps_json(record.spectra) for record in records}
    frame["spectra_json"] = frame["mol_id"].map(spectra_by_mol_id)
    modality_counts = {}
    for record in records:
        for modality in record.spectra:
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
    modality_coverage = {
        modality: count / len(records) if records else 0.0
        for modality, count in sorted(modality_counts.items())
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output)
    summary = {
        "n_records": len(frame),
        "split_counts": frame["split"].value_counts().to_dict() if not frame.empty else {},
        "modality_coverage": modality_coverage,
        "input_files": [str(path) for path in paths],
    }
    write_json(output.with_suffix(".summary.json"), summary)


if __name__ == "__main__":
    main()
