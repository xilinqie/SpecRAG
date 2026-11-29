"""Evaluate SDBS predictions and apply the final flat SpecRAG verifier.

SpectraLLM is evaluated at K=1. SpecRAG is evaluated at K=20 after selecting
the candidate that maximizes candidate consensus plus lambda times agreement
with the top spectrally matched MSD training neighbors. The selected candidate,
retrieval audit, and seven paper metrics are written to structured files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np

from specrag.retrieval.spectral import recall_reference_indices

PAPER_METRICS = (
    "validity",
    "tanimoto",
    "cosine",
    "mces",
    "functional_group",
    "maccs_tanimoto",
    "fraggle",
)
MODALITY_SETS = {
    "nmr": ("c", "h"),
    "ir": ("ir",),
    "ms": ("ms",),
    "nmr_ir": ("c", "h", "ir"),
    "nmr_ms": ("c", "h", "ms"),
    "ir_ms": ("ir", "ms"),
    "all": ("c", "h", "ir", "ms"),
}


class MetricTimeout(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_candidates(rows: list[dict], k: int) -> list[list[dict]]:
    if not rows or len(rows) % k:
        raise ValueError(f"prediction row count {len(rows)} is not a positive multiple of K={k}")
    groups = []
    for start in range(0, len(rows), k):
        group = rows[start : start + k]
        sample_ids = {row.get("sample_id") for row in group}
        labels = {row.get("label") for row in group}
        prompts = {row.get("prompt") for row in group}
        completion_indices = sorted(row.get("completion_index") for row in group)
        if len(sample_ids) != 1 or len(labels) != 1 or len(prompts) != 1:
            raise ValueError(f"unaligned candidate group beginning at row {start}")
        if completion_indices != list(range(k)):
            raise ValueError(f"invalid completion indices at row {start}: {completion_indices}")
        groups.append(group)
    return groups


def select_reranked_candidate(
    candidate_consensus: list[float],
    neighbor_agreement: list[float],
    neighbor_weight: float,
) -> int:
    if not candidate_consensus or len(candidate_consensus) != len(neighbor_agreement):
        raise ValueError("consensus and neighbor-agreement scores must be non-empty and aligned")
    scores = [
        candidate_consensus[index]
        + neighbor_weight * neighbor_agreement[index]
        for index in range(len(candidate_consensus))
    ]
    return max(range(len(scores)), key=scores.__getitem__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--selected-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--method", choices=("spectrallm", "specrag"), required=True)
    parser.add_argument("--modality", choices=tuple(MODALITY_SETS), required=True)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--ref-tag", default="prompt_MultiSpecDataset_train")
    parser.add_argument("--ref-limit", type=int, default=700000)
    parser.add_argument("--recall", type=int, default=80)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--lambda-weight", type=float, default=2.0)
    parser.add_argument("--metric-timeout", type=float, default=60.0)
    parser.add_argument("--expected-samples", type=int, default=928)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_k = 1 if args.method == "spectrallm" else 20
    if args.method == "specrag" and (args.train_file is None or args.cache_dir is None):
        raise ValueError("SpecRAG evaluation requires --train-file and --cache-dir")
    if min(args.recall, args.neighbors) <= 0 or args.neighbors > args.recall:
        raise ValueError("require 0 < neighbors <= recall")
    if args.lambda_weight < 0:
        raise ValueError("--lambda-weight must be non-negative")

    from specrag.retrieval import spectral  # noqa: PLC0415

    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    groups = group_candidates(rows, expected_k)
    if len(groups) != args.expected_samples:
        raise ValueError(f"expected {args.expected_samples} SDBS samples, found {len(groups)}")

    weights = spectral.parse_weights(None)
    active_modalities = MODALITY_SETS[args.modality]
    exact_overlap_queries = 0
    exact_reference_rows_excluded = 0
    fingerprint_cache: dict[int, object] = {}
    if args.method == "specrag":
        reference_metadata, spectral_matrices = spectral.build_reference_database(
            str(args.train_file), args.ref_limit, args.cache_dir, args.ref_tag
        )
        reference_smiles = np.asarray(
            reference_metadata["smiles"].tolist(), dtype=object
        )
        reference_carbon_spectra = (
            [json.loads(value) for value in reference_metadata["c_json"]]
            if "c" in active_modalities
            else []
        )
        reference_proton_spectra = (
            [json.loads(value) for value in reference_metadata["h_json"]]
            if "h" in active_modalities
            else []
        )
        reference_mass_spectra = (
            [json.loads(value) for value in reference_metadata["ms_json"]]
            if "ms" in active_modalities
            else []
        )
    else:
        spectral_matrices = {}
        reference_smiles = np.asarray([], dtype=object)
        reference_carbon_spectra = []
        reference_proton_spectra = []
        reference_mass_spectra = []

    def on_timeout(_signum, _frame):
        raise MetricTimeout()

    if args.metric_timeout > 0:
        signal.signal(signal.SIGALRM, on_timeout)

    selected_rows = []
    totals = {metric: 0.0 for metric in PAPER_METRICS}
    started = time.time()
    for sample_index, group in enumerate(groups):
        label_text = group[0].get("label", "")
        label_smiles = spectral.extract_smiles(label_text)
        label_canonical = spectral.canonicalize_structure(label_smiles)
        if not label_canonical:
            raise ValueError(f"invalid label for sample {sample_index}")
        candidates = [spectral.extract_smiles(row.get("predict", "")) for row in group]
        candidate_fingerprints = [
            spectral.structure_fingerprint(candidate) for candidate in candidates
        ]

        if args.method == "specrag":
            candidate_consensus = [
                sum(
                    spectral.tanimoto_similarity(
                        candidate_fingerprints[candidate_index],
                        candidate_fingerprints[peer_index],
                    )
                    for peer_index in range(expected_k)
                    if peer_index != candidate_index
                )
                / (expected_k - 1)
                for candidate_index in range(expected_k)
            ]
            spectra = spectral.parse_prompt_spectra(group[0].get("prompt", ""))
            available = spectral.available_modalities(spectra)
            active = [
                modality for modality in active_modalities if modality in available
            ]
            if set(active) != set(active_modalities):
                raise ValueError(
                    f"missing modalities for {args.modality} sample {sample_index}: "
                    f"expected {active_modalities}, found {sorted(available)}"
                )
            query_representations = {
                modality: spectral.build_spectral_representation(spectra, modality)
                for modality in active
            }
            per_modality_similarity = {
                modality: spectral_matrices[modality]
                @ query_representations[modality]
                for modality in active
            }
            weight_sum = sum(weights[modality] for modality in active)
            recall_scores = sum(
                weights[modality] * per_modality_similarity[modality] for modality in active
            ) / weight_sum
            excluded = reference_smiles == label_canonical
            excluded_count = int(np.count_nonzero(excluded))
            exact_overlap_queries += int(excluded_count > 0)
            exact_reference_rows_excluded += excluded_count
            recalled_reference_indices = recall_reference_indices(
                recall_scores, excluded, args.recall
            )

            def precise_match(ref_index: int) -> float:
                score = 0.0
                for modality in active:
                    if modality in ("c", "h"):
                        reference = (
                            reference_carbon_spectra[ref_index]
                            if modality == "c"
                            else reference_proton_spectra[ref_index]
                        )
                        value = spectral.match_shift_sets(
                            spectra[modality],
                            reference,
                            sigma=spectral.RERANK_SIGMA[modality],
                        )[0]
                    elif modality == "ms":
                        pairs = reference_mass_spectra[ref_index]
                        value = spectral.spectral_entropy_similarity(
                            spectra["ms"],
                            spectra["intensity"]["ms"],
                            [pair[0] for pair in pairs],
                            [pair[1] for pair in pairs],
                        )
                    else:
                        value = float(
                            query_representations[modality]
                            @ spectral_matrices[modality][ref_index]
                        )
                    score += weights[modality] * value
                return score / weight_sum

            precisely_scored = sorted(
                (
                    (float(precise_match(ref_index)), ref_index)
                    for ref_index in recalled_reference_indices
                ),
                reverse=True,
            )
            neighbor_entries = precisely_scored[: args.neighbors]
            spectral_neighbor_indices = [
                ref_index for _score, ref_index in neighbor_entries
            ]
            neighbor_fingerprints = []
            for ref_index in spectral_neighbor_indices:
                if ref_index not in fingerprint_cache:
                    fingerprint_cache[ref_index] = spectral.structure_fingerprint(
                        str(reference_smiles[ref_index])
                    )
                neighbor_fingerprints.append(fingerprint_cache[ref_index])
            neighbor_agreement = [
                max(
                    (
                        spectral.tanimoto_similarity(
                            candidate_fingerprint, neighbor_fingerprint
                        )
                        for neighbor_fingerprint in neighbor_fingerprints
                    ),
                    default=0.0,
                )
                for candidate_fingerprint in candidate_fingerprints
            ]
            selected_candidate_index = select_reranked_candidate(
                candidate_consensus, neighbor_agreement, args.lambda_weight
            )
            retrieval_audit = {
                "active_modalities": active,
                "exact_reference_matches_excluded": excluded_count,
                "neighbor_indices": spectral_neighbor_indices,
                "neighbor_scores": [score for score, _ref_index in neighbor_entries],
                "candidate_consensus": candidate_consensus,
                "candidate_neighbor_agreement": neighbor_agreement,
                "lambda_weight": args.lambda_weight,
            }
        else:
            selected_candidate_index = 0
            retrieval_audit = None

        if args.metric_timeout > 0:
            signal.setitimer(signal.ITIMER_REAL, args.metric_timeout)
        try:
            metrics = spectral.compute_metrics(
                candidates[selected_candidate_index], label_smiles
            )
        except MetricTimeout as exc:
            raise RuntimeError(
                f"metric computation exceeded {args.metric_timeout}s for sample {sample_index}"
            ) from exc
        finally:
            if args.metric_timeout > 0:
                signal.setitimer(signal.ITIMER_REAL, 0)
        paper_metrics = {metric: float(metrics[metric]) for metric in PAPER_METRICS}
        for metric, value in paper_metrics.items():
            totals[metric] += value
        selected_rows.append(
            {
                "sample_id": group[0].get("sample_id"),
                "source_line": group[0].get("source_line"),
                "method": args.method,
                "modality": args.modality,
                "selected_completion_index": selected_candidate_index,
                "prediction": candidates[selected_candidate_index],
                "label": label_smiles,
                "metrics": paper_metrics,
                "retrieval_audit": retrieval_audit,
            }
        )
        if (sample_index + 1) % 100 == 0:
            elapsed = time.time() - started
            print(
                f"[evaluate] {sample_index + 1}/{len(groups)} elapsed={elapsed:.1f}s",
                flush=True,
            )

    args.selected_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with args.selected_out.open("w", encoding="utf-8") as handle:
        for row in selected_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    means = {metric: totals[metric] / len(selected_rows) for metric in PAPER_METRICS}
    summary = {
        "dataset": "SDBS aligned multimodal intersection",
        "method": args.method,
        "modality": args.modality,
        "samples": len(selected_rows),
        "k": expected_k,
        "selection": (
            "top-1 generation"
            if args.method == "spectrallm"
            else "candidate_consensus + lambda * max_neighbor_ECFP4_Tanimoto"
        ),
        "lambda_weight": args.lambda_weight if args.method == "specrag" else None,
        "recall": args.recall if args.method == "specrag" else None,
        "neighbors": args.neighbors if args.method == "specrag" else None,
        "reference_source": str(args.train_file) if args.method == "specrag" else None,
        "reference_rows": len(reference_smiles) if args.method == "specrag" else None,
        "exact_overlap_queries": exact_overlap_queries if args.method == "specrag" else None,
        "exact_reference_rows_excluded": (
            exact_reference_rows_excluded if args.method == "specrag" else None
        ),
        "predictions_sha256": sha256(args.predictions),
        "selected_sha256": sha256(args.selected_out),
        "metrics": means,
        "elapsed_seconds": time.time() - started,
    }
    args.summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
