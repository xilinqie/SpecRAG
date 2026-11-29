#!/usr/bin/env python3
"""Build aligned SDBS two-modality inputs from the audited single-modality files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SYSTEM_MULTI = (
    "You are a chemist. Given the description of spectras extracted from a compound, "
    "you are skilled at analyzing these spectra to infer whether the compound contains certain "
    "fragments or functional groups, and then combining those information to deduce which compound "
    "these spectra correspond to, and accurately provide the SMILES of the compound."
)
ANSWER = "Please answer strictly in the format ##SMILES: ."
CONFIGS = {
    "nmr_ir": (("nmr", "ir"), ("1H", "13C", "IR")),
    "nmr_ms": (("nmr", "ms"), ("1H", "13C", "MS")),
    "ir_ms": (("ir", "ms"), ("IR", "MS")),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def section_from_prompt(modality: str, prompt: str) -> str:
    if modality == "nmr":
        body = prompt.split("Given multiple spectra, they are ", 1)[1]
        return body.split(". All of these spectra", 1)[0]
    if modality == "ir":
        body = prompt.split("Given ", 1)[1]
        return body.split(", the spectra data includes", 1)[0]
    if modality == "ms":
        body = prompt.split("Given ", 1)[1]
        return body.split(", the spectra data includes", 1)[0]
    raise ValueError(f"unsupported modality: {modality}")


def multi_prompt(sections: list[str]) -> str:
    return (
        "Given multiple spectra, they are "
        + ", ".join(sections)
        + ". All of these spectra are determined by the same compound,  with the wavenumber postions "
        "in reciprocal centimeters as Wavenumbers, the energy postions in eV as Energies and corresponding "
        "intensities as Intensities. Based on the information provided by these spectra, predict which "
        f"compound the spectra correspond to and give the SMILES of that compound. {ANSWER}"
    )


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = {name: load_rows(args.input_dir / f"sdbs_{name}_928.jsonl") for name in ("nmr", "ir", "ms")}
    if len({len(value) for value in rows.values()}) != 1 or len(rows["nmr"]) != 928:
        raise ValueError({name: len(value) for name, value in rows.items()})
    for index in range(928):
        reference = rows["nmr"][index]
        for modality in ("ir", "ms"):
            other = rows[modality][index]
            if (reference["sample_id"], reference["source_line"], reference["response"]) != (
                other["sample_id"], other["source_line"], other["response"]
            ):
                raise ValueError(f"alignment mismatch at row {index} ({modality})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source_files": {}, "output_files": {}, "rows": 928, "configs": {}}
    for name in rows:
        source = args.input_dir / f"sdbs_{name}_928.jsonl"
        manifest["source_files"][source.name] = sha256(source)
    for name, (modalities, labels) in CONFIGS.items():
        output = args.output_dir / f"sdbs_{name}_928.jsonl"
        with output.open("w", encoding="utf-8") as handle:
            for index in range(928):
                base = rows[modalities[0]][index]
                sections = [section_from_prompt(modality, rows[modality][index]["prompt"]) for modality in modalities]
                record = {
                    "sample_id": base["sample_id"],
                    "source_line": base["source_line"],
                    "modalities": list(labels),
                    "system": SYSTEM_MULTI,
                    "prompt": multi_prompt(sections),
                    "response": base["response"],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest["output_files"][output.name] = sha256(output)
        manifest["configs"][name] = {"source_modalities": list(modalities), "modalities": list(labels)}
    (args.output_dir / "pair_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
