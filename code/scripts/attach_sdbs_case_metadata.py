#!/usr/bin/env python3
"""Attach aligned SDBS sample identifiers to generated CASE-RAG prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem


def canonical_response(response: str) -> str:
    smiles = response.partition("##SMILES:")[2].strip().split()[0]
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_rows = [json.loads(line) for line in args.base.read_text(encoding="utf-8").splitlines() if line.strip()]
    case_rows = [json.loads(line) for line in args.case.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(base_rows) != len(case_rows):
        raise ValueError(f"base/CASE count mismatch: {len(base_rows)} != {len(case_rows)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, (base, case) in enumerate(zip(base_rows, case_rows)):
            if canonical_response(base["response"]) != canonical_response(case["response"]):
                raise ValueError(f"base/CASE label mismatch at aligned index {index}")
            case["sample_id"] = base["sample_id"]
            case["source_line"] = base["source_line"]
            case["modalities"] = base["modalities"]
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"attached metadata to {len(case_rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
