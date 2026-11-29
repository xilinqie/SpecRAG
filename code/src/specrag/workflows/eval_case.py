"""Build final leakage-safe evidence-conditioned prompts for evaluation.

Hop 1 retrieves NMR-similar training molecules and votes for core scaffolds.
Hop 2 conditions IR/MS retrieval on those scaffolds and renders conservative,
query-supported substituent evidence. The target structure is used only to
exclude exact reference matches; it is never used to construct the hints.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-jsonl", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path)
    parser.add_argument("--ref-tag", default="prompt_MultiSpecDataset_train")
    parser.add_argument("--ref-limit", type=int, default=700000)
    parser.add_argument("--recall", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--conditioned-k", type=int, default=8)
    parser.add_argument("--min-conditioned", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--min-consensus", type=float, default=0.40)
    parser.add_argument("--fg-fraction", type=float, default=0.40)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if min(args.recall, args.top_k, args.conditioned_k, args.min_conditioned) <= 0:
        raise ValueError("retrieval counts must be positive")
    if args.top_k > args.recall:
        raise ValueError("--top-k cannot exceed --recall")
    if not 0.0 <= args.min_score <= 1.0:
        raise ValueError("--min-score must be in [0, 1]")
    if not 0.0 < args.min_consensus <= 1.0:
        raise ValueError("--min-consensus must be in (0, 1]")
    if not 0.0 < args.fg_fraction <= 1.0:
        raise ValueError("--fg-fraction must be in (0, 1]")
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")


def main() -> None:
    args = parse_args()
    _validate_args(args)

    from specrag.workflows import raftcase  # noqa: PLC0415
    from specrag.evidence import query_support  # noqa: PLC0415
    from specrag.retrieval import spectral  # noqa: PLC0415
    from specrag.chem.annotations import (  # type: ignore  # noqa: PLC0415
        canonicalize_smiles,
        match_functional_groups,
    )

    for path in (args.base_jsonl, args.train_file):
        if not path.is_file():
            raise FileNotFoundError(path)

    reference_metadata, spectral_matrices = spectral.build_reference_database(
        str(args.train_file), args.ref_limit, args.cache_dir, args.ref_tag
    )
    reference_smiles = np.asarray(
        reference_metadata["smiles"].tolist(), dtype=object
    )
    reference_scaffolds = reference_metadata["scaffold"].tolist()
    reference_carbon_spectra = [
        json.loads(value) for value in reference_metadata["c_json"]
    ]
    scaffold_rows: dict[str, list[int]] = defaultdict(list)
    for index, scaffold in enumerate(reference_scaffolds):
        if scaffold:
            scaffold_rows[scaffold].append(index)
    scaffold_rows_np = {
        scaffold: np.asarray(indices, dtype=np.int64)
        for scaffold, indices in scaffold_rows.items()
    }

    group_cache: dict[str, set[str]] = {}

    def groups(smiles: str) -> set[str]:
        if not smiles:
            return set()
        if smiles not in group_cache:
            group_cache[smiles] = {
                name
                for name, present in (match_functional_groups(smiles) or {}).items()
                if present
            }
        return group_cache[smiles]

    rows = [
        json.loads(line)
        for line in args.base_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.audit_out:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)

    audit_rows: list[dict] = []
    injected = 0
    with args.out.open("w", encoding="utf-8") as output:
        for row_index, record in enumerate(rows):
            prompt = record.get("prompt", "")
            target_match = raftcase.SMILES_RE.search(record.get("response", "") or "")
            target = canonicalize_smiles(target_match.group(1)) if target_match else ""
            spectra = spectral.parse_prompt_spectra(prompt)
            modalities = spectral.available_modalities(spectra)
            evidence_block = ""
            audit = {
                "row_index": row_index,
                "sample_id": record.get("sample_id"),
                "injected": False,
                "reason": "carbon_nmr_unavailable",
                "exact_reference_matches_excluded": int(
                    np.count_nonzero(reference_smiles == target)
                ),
            }

            if "c" in modalities:
                carbon_query = spectral.build_spectral_representation(spectra, "c")
                proton_query = (
                    spectral.build_spectral_representation(spectra, "h")
                    if "h" in modalities
                    else None
                )
                nmr_scores = spectral_matrices["c"] @ carbon_query
                if proton_query is not None:
                    nmr_scores = nmr_scores + (
                        spectral_matrices["h"] @ proton_query
                    )
                recalled_reference_indices = (
                    raftcase.recall_reference_indices_excluding_query(
                        nmr_scores, reference_smiles, target, args.recall
                    )
                )
                precise_nmr_matches = sorted(
                    (
                        (
                            spectral.match_shift_sets(
                                spectra["c"],
                                reference_carbon_spectra[ref_index],
                                sigma=spectral.RERANK_SIGMA["c"],
                            )[0],
                            ref_index,
                        )
                        for ref_index in recalled_reference_indices
                    ),
                    reverse=True,
                )[: args.top_k]

                if precise_nmr_matches:
                    nmr_indices = [
                        ref_index for _score, ref_index in precise_nmr_matches
                    ]
                    scaffold_votes = Counter(
                        reference_scaffolds[ref_index]
                        for ref_index in nmr_indices
                        if reference_scaffolds[ref_index]
                    ).most_common(2)
                    best_scaffold, vote_count = (
                        scaffold_votes[0] if scaffold_votes else ("", 0)
                    )
                    gate_score = float(precise_nmr_matches[0][0])
                    scaffold_consensus = vote_count / args.top_k
                    audit.update(
                        {
                            "gate_score": gate_score,
                            "scaffold_consensus": scaffold_consensus,
                            "candidate_scaffolds": scaffold_votes,
                            "reason": "confidence_gate_failed",
                        }
                    )
                    if (
                        gate_score >= args.min_score
                        and best_scaffold
                        and scaffold_consensus >= args.min_consensus
                    ):
                        candidate_cores = [
                            (scaffold, count)
                            for scaffold, count in scaffold_votes
                            if scaffold
                        ]
                        conditioned_arrays = [
                            scaffold_rows_np[scaffold]
                            for scaffold, _count in candidate_cores
                            if scaffold in scaffold_rows_np
                        ]
                        conditioned = (
                            np.unique(np.concatenate(conditioned_arrays))
                            if conditioned_arrays
                            else np.asarray([], dtype=np.int64)
                        )
                        if target:
                            conditioned = conditioned[
                                reference_smiles[conditioned] != target
                            ]

                        infrared_query = (
                            spectral.build_spectral_representation(spectra, "ir")
                            if "ir" in modalities
                            else None
                        )
                        mass_query = (
                            spectral.build_spectral_representation(spectra, "ms")
                            if "ms" in modalities
                            else None
                        )
                        if len(conditioned) >= args.min_conditioned:
                            conditioned_scores = nmr_scores[conditioned].copy()
                            if infrared_query is not None:
                                conditioned_scores += (
                                    spectral_matrices["ir"][conditioned]
                                    @ infrared_query
                                )
                            if mass_query is not None:
                                conditioned_scores += (
                                    spectral_matrices["ms"][conditioned] @ mass_query
                                )
                            spectral_neighbor_indices = [
                                int(conditioned[offset])
                                for offset in np.argsort(-conditioned_scores)[
                                    : args.conditioned_k
                                ]
                            ]
                        else:
                            spectral_neighbor_indices = list(nmr_indices)
                            if infrared_query is not None:
                                spectral_neighbor_indices.extend(
                                    raftcase.recall_reference_indices_excluding_query(
                                        spectral_matrices["ir"] @ infrared_query,
                                        reference_smiles,
                                        target,
                                        args.top_k,
                                    )
                                )
                            if mass_query is not None:
                                spectral_neighbor_indices.extend(
                                    raftcase.recall_reference_indices_excluding_query(
                                        spectral_matrices["ms"] @ mass_query,
                                        reference_smiles,
                                        target,
                                        args.top_k,
                                    )
                                )

                        votes: Counter[str] = Counter()
                        for ref_index in spectral_neighbor_indices:
                            votes.update(groups(str(reference_smiles[ref_index])))
                        threshold = max(
                            2,
                            int(
                                round(
                                    args.fg_fraction
                                    * len(spectral_neighbor_indices)
                                )
                            ),
                        )
                        spectral_support = query_support.detect_query_spectral_support(
                            spectra
                        )
                        substituent_evidence = [
                            name
                            for name, count in votes.most_common()
                            if count >= threshold
                            and (
                                query_support.FUNCTIONAL_GROUP_SPECTRAL_GATES[
                                    name
                                ](spectral_support, None)
                                if name
                                in query_support.FUNCTIONAL_GROUP_SPECTRAL_GATES
                                else True
                            )
                            and name not in groups(best_scaffold)
                        ][:6]
                        molecular_weight, neutral_losses = (
                            query_support.extract_ms_spectral_cues(spectra["ms"])
                            if "ms" in modalities
                            else (None, [])
                        )
                        infrared_band_cues = (
                            query_support.detect_ir_band_cues(spectra["ir"])
                            if "ir" in modalities
                            else []
                        )
                        evidence_block = raftcase.render_hierarchical_evidence(
                            candidate_cores,
                            substituent_evidence,
                            molecular_weight,
                            neutral_losses,
                            infrared_band_cues,
                        )
                        injected += 1
                        audit.update(
                            {
                                "injected": True,
                                "reason": "accepted",
                                "neighbor_indices": spectral_neighbor_indices,
                                "substituent_evidence": substituent_evidence,
                            }
                        )

            spectra_text = raftcase.strip_answer_schema(prompt)
            rendered_evidence = f"\n\n{evidence_block}" if evidence_block else ""
            evidence_conditioned_prompt = (
                f"{spectra_text}{rendered_evidence}\n\n"
                f"{raftcase.COARSE_TO_FINE_INSTRUCTION}"
            )
            result = dict(record)
            result["system"] = record.get("system") or raftcase.SYSTEM_PROMPT
            result["prompt"] = evidence_conditioned_prompt
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            audit_rows.append(audit)

    if args.audit_out:
        with args.audit_out.open("w", encoding="utf-8") as handle:
            for audit in audit_rows:
                handle.write(json.dumps(audit, ensure_ascii=False) + "\n")
    print(
        f"[done] rows={len(rows)} hierarchical_hints={injected} "
        f"out={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
