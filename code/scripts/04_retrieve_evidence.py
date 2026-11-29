"""Retrieve hierarchical evidence for a registry molecule."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.index.store import load_tree
from specrag.io import loads_json
from specrag.retrieval.retriever import retrieve_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--mol-id", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exclude-self", action="store_true")
    parser.add_argument("--exclude-same-smiles", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    registry = pd.read_parquet(args.registry)
    row = registry[registry["mol_id"] == args.mol_id].iloc[0]
    spectra = loads_json(row.get("spectra_json", "{}"))
    tree = load_tree(args.index_dir)
    result = retrieve_evidence(
        spectra if isinstance(spectra, dict) else {},
        tree,
        top_k=args.top_k,
        exclude_mol_ids=[args.mol_id] if args.exclude_self else None,
        exclude_canonical_smiles=[row["canonical_smiles"]] if args.exclude_same_smiles else None,
    )
    payload = {
        "motif_votes": result.motif_votes,
        "candidate_support": result.candidate_support,
        "conflicts": result.conflicts,
        "chains": [
            {"score": chain.score, "labels": [node.label for node in chain.nodes], "reasons": chain.reasons}
            for chain in result.chains
        ],
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
