"""Build hierarchical evidence nodes from an MSD registry."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.data.msd import MoleculeRecord
from specrag.evidence.generator import generate_evidence_nodes
from specrag.io import loads_json, nodes_to_frame, write_json


def _summary_path(output: Path) -> Path:
    return output.with_suffix(".summary.json")


def _record_from_payload(row: dict[str, Any]) -> MoleculeRecord:
    spectra = loads_json(row.get("spectra_json", "{}"))
    return MoleculeRecord(
        mol_id=int(row["mol_id"]),
        smiles=str(row["smiles"]),
        canonical_smiles=str(row["canonical_smiles"]),
        molecular_formula=row.get("molecular_formula"),
        spectra=spectra if isinstance(spectra, dict) else {},
        source_path=str(row.get("source_path", "")),
        row_index=int(row.get("row_index", 0)),
        split=str(row.get("split", "")),
    )


def _nodes_for_payload(row: dict[str, Any]):
    return generate_evidence_nodes(_record_from_payload(row))


def _write_part(output: Path, nodes: list, part_index: int) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    part_path = output / f"part-{part_index:05d}.parquet"
    nodes_to_frame(nodes).to_parquet(part_path)
    return part_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", nargs="*", default=None, help="Optional registry splits to process, e.g. train.")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes for evidence generation.")
    parser.add_argument("--chunksize", type=int, default=128, help="Multiprocessing chunksize.")
    parser.add_argument("--progress-every", type=int, default=10000)
    parser.add_argument(
        "--flush-node-every",
        type=int,
        default=0,
        help="Write a parquet dataset part after this many nodes. Default 0 keeps legacy single-file output.",
    )
    args = parser.parse_args()

    registry = pd.read_parquet(args.registry)
    if args.splits:
        registry = registry[registry["split"].astype(str).isin(set(args.splits))].copy()
    rows = registry.to_dict("records")
    output = Path(args.output)
    nodes = []
    start = time.time()
    total = len(rows)
    n_nodes = 0
    part_index = 0
    part_paths: list[str] = []
    kind_counts: Counter[str] = Counter()

    def add_nodes(chunk) -> None:
        nonlocal nodes, n_nodes, part_index
        nodes.extend(chunk)
        n_nodes += len(chunk)
        kind_counts.update(node.kind for node in chunk)
        if args.flush_node_every and len(nodes) >= args.flush_node_every:
            part_path = _write_part(output, nodes, part_index)
            part_paths.append(str(part_path))
            part_index += 1
            nodes = []

    if args.workers > 1 and rows:
        with Pool(processes=args.workers) as pool:
            for index, chunk in enumerate(pool.imap_unordered(_nodes_for_payload, rows, chunksize=max(1, args.chunksize)), start=1):
                add_nodes(chunk)
                if args.progress_every and index % args.progress_every == 0:
                    elapsed = max(time.time() - start, 1e-6)
                    rate = index / elapsed
                    print(f"processed {index}/{total} records; nodes={n_nodes}; parts={part_index}; rate={rate:.1f} records/s", flush=True)
    else:
        for index, row in enumerate(rows, start=1):
            add_nodes(_nodes_for_payload(row))
            if args.progress_every and index % args.progress_every == 0:
                elapsed = max(time.time() - start, 1e-6)
                rate = index / elapsed
                print(f"processed {index}/{total} records; nodes={n_nodes}; parts={part_index}; rate={rate:.1f} records/s", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    if args.flush_node_every:
        if nodes:
            part_path = _write_part(output, nodes, part_index)
            part_paths.append(str(part_path))
            part_index += 1
    else:
        nodes_to_frame(nodes).to_parquet(output)
    write_json(
        _summary_path(output),
        {
            "n_records": len(rows),
            "splits": args.splits,
            "workers": args.workers,
            "elapsed_seconds": time.time() - start,
            "flush_node_every": args.flush_node_every,
            "n_parts": part_index,
            "part_paths": part_paths,
            "n_nodes": n_nodes,
            "kind_counts": kind_counts,
        },
    )


if __name__ == "__main__":
    main()
