"""Export SpectraLLM-compatible prompt corpora."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.evidence.renderer import render_hierarchical_evidence
from specrag.index.store import load_tree
from specrag.io import loads_json
from specrag.prompt.spectrallm import build_spectrallm_prompt, build_system_prompt
from specrag.retrieval.retriever import retrieve_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    registry = pd.read_parquet(args.registry)
    if "split" in registry.columns:
        registry = registry[registry["split"] == args.split]
    tree = load_tree(args.index_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for _, row in registry.iterrows():
            spectra = loads_json(row.get("spectra_json", "{}"))
            result = retrieve_evidence(
                spectra,
                tree,
                exclude_mol_ids=[int(row["mol_id"])],
                exclude_canonical_smiles=[row["canonical_smiles"]],
            )
            evidence_text = render_hierarchical_evidence(result)
            prompt = build_spectrallm_prompt(
                spectra,
                evidence_text=evidence_text,
            )
            handle.write(json.dumps({
                "system": build_system_prompt(),
                "prompt": prompt,
                "response": f"##SMILES: {row['canonical_smiles']}",
                "mol_id": int(row["mol_id"]),
            }) + "\n")


if __name__ == "__main__":
    main()
