"""Build leakage-safe evidence-conditioned prompts for SDBS IR/MS inference.

The trained evidence-conditioned prompt builder derives a scaffold only when 13C NMR is
available. For IR/MS-only evaluation, this script instead retrieves
MSD training references in the observed modality and injects conservative
chemical evidence: query-supported functional-group consensus plus diagnostic
IR bands or MS mass/neutral-loss cues. It explicitly abstains from claiming a
core scaffold that IR or MS alone cannot establish.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from specrag.retrieval.spectral import recall_reference_indices


def functional_group_consensus(
    neighbor_smiles: Iterable[str],
    match_groups: Callable[[str], dict[str, bool]],
    supported: Callable[[str], bool],
    fraction: float,
) -> list[tuple[str, int, int]]:
    """Return query-supported functional groups shared by enough neighbors."""
    smiles = list(neighbor_smiles)
    counts: Counter[str] = Counter()
    for value in smiles:
        for name, present in (match_groups(value) or {}).items():
            if present:
                counts[name] += 1
    minimum = max(2, int(round(fraction * len(smiles))))
    return [
        (name, occurrences, len(smiles))
        for name, occurrences in counts.most_common()
        if occurrences >= minimum and supported(name)
    ][:6]


def render_abstaining_evidence(
    modality: str,
    groups: list[tuple[str, int, int]],
    molecular_weight: float | None,
    neutral_losses: list[str],
    infrared_band_cues: list[str],
) -> str:
    """Render evidence that abstains from inventing an unsupported scaffold."""
    display = {"ir": "IR", "ms": "MS", "ir_ms": "IR/MS"}[modality]
    evidence_label = f"{display}-only" if modality in {"ir", "ms"} else display
    lines = [
        "[RETRIEVED HINTS - nearest analogues; the query compound is excluded]",
        f"- candidate core scaffold(s): not reliably inferred from {evidence_label} evidence",
    ]
    group_text = ", ".join(f"{name} ({count}/{total})" for name, count, total in groups)
    detail = "- likely substituents (IR/MS, core groups excluded): " + (group_text or "none clear")
    if molecular_weight is not None:
        detail += f"; heaviest observed ion ~ {molecular_weight:.0f} Da"
    if neutral_losses:
        detail += "; neutral losses " + ", ".join(neutral_losses)
    if infrared_band_cues:
        detail += "; IR bands " + ", ".join(infrared_band_cues[:4])
    lines.append(detail)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-jsonl", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--modality", choices=("ir", "ms", "ir_ms"), required=True)
    parser.add_argument("--ref-tag", default="prompt_MultiSpecDataset_train")
    parser.add_argument("--ref-limit", type=int, default=700000)
    parser.add_argument("--recall", type=int, default=80)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument(
        "--fg-frac", dest="functional_group_fraction", type=float, default=0.40
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="process only the first N rows; 0 processes the full input",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.functional_group_fraction <= 1:
        raise ValueError("--fg-frac must be in (0, 1]")
    if min(args.recall, args.neighbors, args.batch_size) <= 0:
        raise ValueError("--recall, --neighbors, and --batch-size must be positive")
    if args.neighbors > args.recall:
        raise ValueError("--neighbors cannot exceed --recall")
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")

    from specrag.evidence import query_support  # noqa: PLC0415
    from specrag.retrieval import spectral  # noqa: PLC0415
    from specrag.workflows import raftcase  # noqa: PLC0415
    from specrag.chem.annotations import canonicalize_smiles, match_functional_groups  # type: ignore  # noqa: PLC0415

    for path in (args.base_jsonl, args.train_file, args.cache_dir):
        if not path.exists():
            raise FileNotFoundError(path)

    reference_metadata, spectral_matrices = spectral.build_reference_database(
        str(args.train_file), args.ref_limit, args.cache_dir, args.ref_tag
    )
    reference_smiles = np.asarray(
        reference_metadata["smiles"].tolist(), dtype=object
    )
    active_modalities = ("ir", "ms") if args.modality == "ir_ms" else (args.modality,)
    reference_mass_spectra = (
        reference_metadata["ms_json"].tolist()
        if "ms" in active_modalities
        else []
    )
    weights = spectral.parse_weights(None)
    weight_sum = sum(weights[modality] for modality in active_modalities)

    rows = [
        json.loads(line)
        for line in args.base_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    parsed: list[tuple[dict, dict, str, dict[str, np.ndarray]]] = []
    for index, record in enumerate(rows):
        match = raftcase.SMILES_RE.search(record.get("response", "") or "")
        target = canonicalize_smiles(match.group(1)) if match else ""
        if not target:
            raise ValueError(f"invalid target SMILES at aligned index {index}")
        spectra = spectral.parse_prompt_spectra(record.get("prompt", ""))
        modalities = spectral.available_modalities(spectra)
        if modalities != set(active_modalities):
            raise ValueError(
                f"expected only {active_modalities} at aligned index {index}, "
                f"found {sorted(modalities)}"
            )
        parsed.append(
            (
                record,
                spectra,
                target,
                {
                    modality: spectral.build_spectral_representation(
                        spectra, modality
                    )
                    for modality in active_modalities
                },
            )
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    evidence_rows: list[dict] = []
    audit_rows: list[dict] = []
    exact_overlap_queries = 0
    exact_references_excluded = 0
    group_rows = 0

    for start in range(0, len(parsed), args.batch_size):
        batch = parsed[start : start + args.batch_size]
        similarities = sum(
            weights[modality]
            * (
                spectral_matrices[modality]
                @ np.stack([item[3][modality] for item in batch], axis=1)
            )
            for modality in active_modalities
        ) / weight_sum
        for offset, (record, spectra, target, query_representations) in enumerate(batch):
            column = similarities[:, offset]
            excluded = reference_smiles == target
            excluded_count = int(np.count_nonzero(excluded))
            exact_overlap_queries += int(excluded_count > 0)
            exact_references_excluded += excluded_count
            recalled_reference_indices = recall_reference_indices(
                column, excluded, args.recall
            )
            if "ms" in active_modalities:
                precisely_scored_references = []
                for reference_index in recalled_reference_indices:
                    score = 0.0
                    if "ir" in active_modalities:
                        score += weights["ir"] * float(
                            query_representations["ir"]
                            @ spectral_matrices["ir"][reference_index]
                        )
                    mass_peak_pairs = json.loads(
                        reference_mass_spectra[reference_index]
                    )
                    score += weights["ms"] * spectral.spectral_entropy_similarity(
                        spectra["ms"],
                        spectra["intensity"]["ms"],
                        [pair[0] for pair in mass_peak_pairs],
                        [pair[1] for pair in mass_peak_pairs],
                    )
                    score /= weight_sum
                    precisely_scored_references.append(
                        (float(score), reference_index)
                    )
                precisely_scored_references.sort(reverse=True)
                spectral_neighbor_indices = [
                    reference_index
                    for _score, reference_index in precisely_scored_references[
                        : args.neighbors
                    ]
                ]
                neighbor_scores = [
                    score
                    for score, _reference_index in precisely_scored_references[
                        : args.neighbors
                    ]
                ]
            else:
                spectral_neighbor_indices = recalled_reference_indices[: args.neighbors]
                neighbor_scores = [
                    float(column[reference_index])
                    for reference_index in spectral_neighbor_indices
                ]

            spectral_support = query_support.detect_query_spectral_support(spectra)

            def supported(group: str) -> bool:
                gate = query_support.FUNCTIONAL_GROUP_SPECTRAL_GATES.get(group)
                return bool(gate(spectral_support, None)) if gate is not None else True

            functional_groups = functional_group_consensus(
                [
                    str(reference_smiles[index])
                    for index in spectral_neighbor_indices
                ],
                match_functional_groups,
                supported,
                args.functional_group_fraction,
            )
            group_rows += int(bool(functional_groups))
            if "ir" in active_modalities:
                infrared_band_cues = query_support.detect_ir_band_cues(spectra["ir"])
            else:
                infrared_band_cues = []
            if "ms" in active_modalities:
                molecular_weight, neutral_loss_cues = (
                    query_support.extract_ms_spectral_cues(spectra["ms"])
                )
            else:
                molecular_weight, neutral_loss_cues = None, []

            evidence_block = render_abstaining_evidence(
                args.modality,
                functional_groups,
                molecular_weight,
                neutral_loss_cues,
                infrared_band_cues,
            )
            spectra_text = raftcase.strip_answer_schema(record.get("prompt", ""))
            output = {
                "sample_id": record.get("sample_id"),
                "source_line": record.get("source_line"),
                "modalities": record.get("modalities"),
                "system": raftcase.SYSTEM_PROMPT,
                "prompt": spectra_text
                + "\n\n"
                + evidence_block
                + "\n\n"
                + raftcase.COARSE_TO_FINE_INSTRUCTION,
                "response": f"##SMILES: {target}",
            }
            evidence_rows.append(output)
            audit_rows.append(
                {
                    "sample_id": record.get("sample_id"),
                    "source_line": record.get("source_line"),
                    "modality": args.modality,
                    "exact_reference_matches_excluded": excluded_count,
                    "neighbor_indices": spectral_neighbor_indices,
                    "neighbor_smiles": [
                        str(reference_smiles[index])
                        for index in spectral_neighbor_indices
                    ],
                    "neighbor_scores": neighbor_scores,
                    "functional_group_consensus": [
                        {"name": name, "count": count, "neighbors": total}
                        for name, count, total in functional_groups
                    ],
                    "ir_bands": infrared_band_cues,
                    "heaviest_observed_ion": molecular_weight,
                    "neutral_losses": neutral_loss_cues,
                }
            )
        print(
            f"[evidence] {min(start + args.batch_size, len(parsed))}/{len(parsed)}",
            flush=True,
        )

    if len(evidence_rows) != len(rows) or len(audit_rows) != len(rows):
        raise RuntimeError("output alignment changed while building evidence")
    with args.out.open("w", encoding="utf-8") as handle:
        for row in evidence_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.audit_out.open("w", encoding="utf-8") as handle:
        for row in audit_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "modality": args.modality,
        "query_rows": len(rows),
        "evidence_injected": len(evidence_rows),
        "functional_group_consensus_rows": group_rows,
        "reference_rows": len(reference_smiles),
        "reference_source": str(args.train_file),
        "ref_tag": args.ref_tag,
        "ref_limit": args.ref_limit,
        "recall": args.recall,
        "neighbors": args.neighbors,
        "fg_fraction": args.functional_group_fraction,
        "exact_overlap_queries": exact_overlap_queries,
        "exact_reference_rows_excluded": exact_references_excluded,
        "exact_match_exclusion_rule": "canonical reference SMILES != canonical query SMILES",
        "scaffold_policy": "abstain for IR/MS-only inputs; no scaffold is inferred",
    }
    args.summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
