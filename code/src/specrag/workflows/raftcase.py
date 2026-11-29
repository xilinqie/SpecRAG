"""Build the final evidence-conditioned fine-tuning dataset (ShareGPT).

INPUT (human)  = spectra + multi-hop RETRIEVAL HINTS (noisy, leakage-safe, gated):
                 candidate core scaffold(s) [hop-1, NMR] + likely substituents [hop-2, IR/MS
                 conditioned on the cores, core FGs subtracted].
TARGET (gpt)   = an evidence state + a coarse-to-fine target built from the TRUE molecule:
                 [EVIDENCE: reliable|unreliable|none] -> Assessment (adopt / discard+correct /
                 no-analogue) -> Step 1 true scaffold -> Step 2 true substituents -> Step 3 ##SMILES.

The final recipe makes fine-tuning robust to noisy retrieval:
 (a) EXPLICIT CORRECTION: whenever the shown hint scaffold does not contain the true scaffold, the
     target opens with [EVIDENCE: unreliable] and an Assessment that discards the hint and derives
     the core from the spectra (instead of silently emitting the truth -> the model now SEES the
     correction demonstrated, closing the implicit-correction gap).
 (b) HARD-NEGATIVE DISTRACTORS: a tuned fraction of the gate-FAILED rows (which currently carry no
     hint and teach nothing about robustness) get a plausible-but-wrong retrieved scaffold injected
     as the hint, paired with an unreliable/correct target. Distractors come only from spectrally
     retrieved reference scaffolds != the true scaffold (a genuine near-miss, leakage-safe).
 (c) REFLECTION TOKEN: the binary gate becomes an emitted [EVIDENCE: ...] token the model learns to
     produce, i.e. a learned trust/abstain signal (Self-RAG style). This also relieves the MS
     validity regression: on [EVIDENCE: none/unreliable] the model leans on the spectra, not a hint.

The public entry point emits only the final hierarchical evidence-conditioned dataset.
Query canonical SMILES are excluded from every reference-neighbour lookup.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from specrag.evidence import query_support  # noqa: E402
from specrag.retrieval import spectral  # noqa: E402
from specrag.chem.annotations import (  # noqa: E402
    canonicalize_smiles,
    extract_murcko_scaffold,
    match_functional_groups,
)

SMILES_RE = re.compile(r"##SMILES:\s*([^\s]+)")
ANSWER_SCHEMA = "Please answer strictly in the format ##SMILES: ."
SYSTEM_PROMPT = (
    "You are a chemist. Given the description of spectras extracted from a compound, you are "
    "skilled at analyzing these spectra to infer fragments or functional groups, then combining "
    "that information to deduce the SMILES of the compound."
)
COARSE_TO_FINE_INSTRUCTION = (
    "Work step by step: (1) identify the core scaffold, (2) identify the substituents "
    "beyond the core, (3) assemble them into the full structure and end with the final "
    "answer line in the format ##SMILES: <smiles>."
)

# Evidence-state tokens emitted at the head of the coarse-to-fine target.
EVIDENCE_STATE_TOKENS = {
    "reliable": "[EVIDENCE: reliable]",
    "unreliable": "[EVIDENCE: unreliable]",
    "none": "[EVIDENCE: none]",
}


def render_hierarchical_evidence(
    scaffold_hypotheses,
    substituent_evidence,
    molecular_weight,
    neutral_loss_cues,
    infrared_band_cues,
):
    lines = ["[RETRIEVED HINTS - nearest analogues; the query compound is excluded]"]
    lines.append(
        "- candidate core scaffold(s): "
        + "; ".join(
            f"{scaffold} ({count}/5)" for scaffold, count in scaffold_hypotheses
        )
    )
    substituent_line = "- likely substituents (IR/MS, core groups excluded): " + (
        ", ".join(substituent_evidence) if substituent_evidence else "none clear"
    )
    if molecular_weight is not None:
        substituent_line += f"; molecular weight ~ {molecular_weight:.0f} Da"
    if neutral_loss_cues:
        substituent_line += f"; neutral losses {', '.join(neutral_loss_cues)}"
    if infrared_band_cues:
        substituent_line += f"; IR bands {', '.join(infrared_band_cues[:4])}"
    lines.append(substituent_line)
    return "\n".join(lines)


recall_reference_indices_excluding_query = (
    spectral.recall_reference_indices_excluding_query
)


def _render_evidence_assessment(evidence_state, top_scaffold_hypothesis):
    if evidence_state == "reliable":
        return (f"Assessment: the retrieved core scaffold ({top_scaffold_hypothesis}) is consistent with the "
                "spectra; adopt it as the core.")
    if evidence_state == "unreliable":
        return (f"Assessment: the retrieved core scaffold ({top_scaffold_hypothesis}) is not supported by the "
                "spectra; discard it and derive the core from the shifts.")
    return "Assessment: no reliable analogue was retrieved; derive the structure directly from the spectra."


def build_evidence_conditioned_target(
    scaffold,
    substituent_evidence,
    smiles,
    evidence_state,
    top_scaffold_hypothesis,
):
    evidence_token = EVIDENCE_STATE_TOKENS[evidence_state]
    assessment = _render_evidence_assessment(
        evidence_state, top_scaffold_hypothesis
    )
    scaffold_step = (
        f"Step 1 - core scaffold: {scaffold}."
        if scaffold
        else "Step 1 - core scaffold: acyclic (no ring system)."
    )
    substituent_step = "Step 2 - substituents beyond the core: " + (
        ", ".join(substituent_evidence) if substituent_evidence else "none"
    ) + "."
    assembly_step = f"Step 3 - assembled molecule:\n##SMILES: {smiles}"
    return "\n".join(
        [evidence_token, assessment, scaffold_step, substituent_step, assembly_step]
    )


def strip_answer_schema(prompt):
    return (
        prompt.split(ANSWER_SCHEMA)[0].rstrip()
        if ANSWER_SCHEMA in prompt
        else prompt.rstrip()
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-jsonl", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--n", dest="limit", type=int, default=0)
    parser.add_argument("--ref-tag", default="prompt_MultiSpecDataset_train")
    parser.add_argument("--ref-limit", type=int, default=700000)
    parser.add_argument("--recall", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cond-k", dest="conditioned_neighbors", type=int, default=8)
    parser.add_argument(
        "--min-cond", dest="minimum_conditioned_references", type=int, default=5
    )
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--min-consensus", type=float, default=0.4)
    parser.add_argument(
        "--fg-frac", dest="functional_group_fraction", type=float, default=0.40
    )
    parser.add_argument("--distractor-frac", dest="distractor_fraction", type=float, default=0.30,
                    help="fraction of gate-FAILED rows with a near-miss scaffold to inject as a "
                         "hard-negative distractor hint (paired with an unreliable/correct target)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducible distractor draws")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    random_generator = random.Random(args.seed)

    reference_metadata, spectral_matrices = spectral.build_reference_database(
        args.train_file,
        args.ref_limit,
        args.cache_dir,
        args.ref_tag,
    )
    reference_smiles = reference_metadata["smiles"].tolist()
    reference_scaffolds = reference_metadata["scaffold"].tolist()
    reference_carbon_spectra = [
        json.loads(value) for value in reference_metadata["c_json"]
    ]
    scaffold_reference_indices = defaultdict(list)
    for reference_index, scaffold in enumerate(reference_scaffolds):
        if scaffold:
            scaffold_reference_indices[scaffold].append(reference_index)
    scaffold_reference_indices = {
        scaffold: np.asarray(indices, dtype=np.int64)
        for scaffold, indices in scaffold_reference_indices.items()
    }

    functional_group_cache: dict[str, set] = {}

    def functional_groups_for_structure(smiles):
        if not smiles:
            return set()
        if smiles not in functional_group_cache:
            functional_group_cache[smiles] = {
                name
                for name, is_present in (
                    match_functional_groups(smiles) or {}
                ).items()
                if is_present
            }
        return functional_group_cache[smiles]

    def count_neighbor_functional_groups(reference_indices):
        functional_group_counts = Counter()
        for reference_index in reference_indices:
            for name, is_present in match_functional_groups(
                reference_smiles[int(reference_index)]
            ).items():
                if is_present:
                    functional_group_counts[name] += 1
        return functional_group_counts

    def render_evidence_from_neighbors(
        scaffold_hypotheses,
        spectra,
        modalities,
        neighbor_indices,
    ):
        """Render both hierarchy levels from an already selected reference-neighbour set."""
        spectral_support = query_support.detect_query_spectral_support(spectra)
        molecular_weight, neutral_loss_cues = (
            query_support.extract_ms_spectral_cues(spectra["ms"])
            if "ms" in modalities
            else (None, [])
        )
        infrared_band_cues = (
            query_support.detect_ir_band_cues(spectra["ir"])
            if "ir" in modalities
            else []
        )
        functional_group_counts = count_neighbor_functional_groups(neighbor_indices)
        minimum_count = max(
            2,
            int(
                round(
                    args.functional_group_fraction * len(neighbor_indices)
                )
            ),
        )
        top_scaffold = scaffold_hypotheses[0][0]
        substituent_evidence = [
            name
            for name, count in functional_group_counts.most_common()
            if count >= minimum_count
            and (
                query_support.FUNCTIONAL_GROUP_SPECTRAL_GATES[name](
                    spectral_support, None
                )
                if name in query_support.FUNCTIONAL_GROUP_SPECTRAL_GATES
                else True
            )
        ]
        substituent_evidence = [
            name
            for name in substituent_evidence
            if name not in functional_groups_for_structure(top_scaffold)
        ][:6]
        return render_hierarchical_evidence(
            scaffold_hypotheses,
            substituent_evidence,
            molecular_weight,
            neutral_loss_cues,
            infrared_band_cues,
        )

    def build_hierarchical_evidence(
        scaffold_hypotheses,
        spectra,
        modalities,
        nmr_similarity_scores,
        nmr_neighbor_indices,
        query_smiles,
    ):
        """hop-2: given candidate core scaffold(s), render the full retrieved-hints block.
        Identical computation to the original gate-pass path; reused for distractor cores too."""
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
        conditioned_arrays = [
            scaffold_reference_indices[scaffold]
            for scaffold, _count in scaffold_hypotheses
            if scaffold in scaffold_reference_indices
        ]
        conditioned_indices = (
            np.unique(np.concatenate(conditioned_arrays))
            if conditioned_arrays
            else np.array([], dtype=np.int64)
        )
        if len(conditioned_indices):
            conditioned_indices = conditioned_indices[
                np.array(
                    [
                        reference_smiles[int(reference_index)] != query_smiles
                        for reference_index in conditioned_indices
                    ],
                    dtype=bool,
                )
            ]
        if len(conditioned_indices) >= args.minimum_conditioned_references:
            conditioned_scores = nmr_similarity_scores[conditioned_indices].copy()
            if infrared_query is not None:
                conditioned_scores = conditioned_scores + (
                    spectral_matrices["ir"][conditioned_indices] @ infrared_query
                )
            if mass_query is not None:
                conditioned_scores = conditioned_scores + (
                    spectral_matrices["ms"][conditioned_indices] @ mass_query
                )
            selected_neighbors = [
                int(conditioned_indices[offset])
                for offset in np.argsort(-conditioned_scores)[
                    : args.conditioned_neighbors
                ]
            ]
        else:
            selected_neighbors = list(nmr_neighbor_indices)
            if infrared_query is not None:
                selected_neighbors += [
                    int(reference_index)
                    for reference_index in np.argsort(
                        -(spectral_matrices["ir"] @ infrared_query)
                    )[: args.top_k]
                    if reference_smiles[int(reference_index)] != query_smiles
                ]
            if mass_query is not None:
                selected_neighbors += [
                    int(reference_index)
                    for reference_index in np.argsort(
                        -(spectral_matrices["ms"] @ mass_query)
                    )[: args.top_k]
                    if reference_smiles[int(reference_index)] != query_smiles
                ]
        return render_evidence_from_neighbors(
            scaffold_hypotheses, spectra, modalities, selected_neighbors
        )

    rows = [
        json.loads(line)
        for line in args.base_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    output_directory = args.out_dir
    output_directory.mkdir(parents=True, exist_ok=True)
    output_handle = (output_directory / f"{args.tag}_case.jsonl").open("w")
    valid_record_count = 0
    reliable_count = unreliable_count = distractor_count = no_evidence_count = 0

    for row_index, record in enumerate(rows):
        prompt = record.get("prompt", "")
        smiles_match = SMILES_RE.search(record.get("response", "") or "")
        if not smiles_match:
            continue
        target_smiles = canonicalize_smiles(smiles_match.group(1))
        if not target_smiles:
            continue
        valid_record_count += 1
        scaffold = extract_murcko_scaffold(target_smiles) or ""
        target_functional_groups = {
            name
            for name, is_present in (
                match_functional_groups(target_smiles) or {}
            ).items()
            if is_present
        }
        target_substituent_groups = sorted(
            target_functional_groups - functional_groups_for_structure(scaffold)
        )
        # ---- multi-hop retrieval HINTS (leakage-safe) + reflection label ----
        evidence_state, top_scaffold_hypothesis, evidence_block = "none", "", ""
        spectra = spectral.parse_prompt_spectra(prompt)
        modalities = spectral.available_modalities(spectra)
        if "c" in modalities:
            carbon_query = spectral.build_spectral_representation(spectra, "c")
            proton_query = (
                spectral.build_spectral_representation(spectra, "h")
                if "h" in modalities
                else None
            )
            nmr_similarity_scores = spectral_matrices["c"] @ carbon_query + (
                (spectral_matrices["h"] @ proton_query)
                if proton_query is not None
                else 0.0
            )
            recalled_reference_indices = recall_reference_indices_excluding_query(
                nmr_similarity_scores,
                reference_smiles,
                target_smiles,
                args.recall,
            )
            precise_nmr_matches = sorted(
                (
                    (
                        spectral.match_shift_sets(
                            spectra["c"],
                            reference_carbon_spectra[reference_index],
                            sigma=spectral.RERANK_SIGMA["c"],
                        )[0],
                        reference_index,
                    )
                    for reference_index in recalled_reference_indices
                ),
                reverse=True,
            )[: args.top_k]
            if precise_nmr_matches:
                gate_score = max(score for score, _reference_index in precise_nmr_matches)
                nmr_neighbor_indices = [
                    reference_index
                    for _score, reference_index in precise_nmr_matches
                ]
                retrieved_scaffolds = [
                    reference_scaffolds[reference_index]
                    for reference_index in nmr_neighbor_indices
                    if reference_scaffolds[reference_index]
                ]
                scaffold_votes = Counter(retrieved_scaffolds).most_common(2)
                modal_scaffold, modal_count = (
                    scaffold_votes[0] if scaffold_votes else ("", 0)
                )
                candidate_scaffolds = [
                    candidate_scaffold
                    for candidate_scaffold, _count in scaffold_votes
                    if candidate_scaffold
                ]
                gate_pass = (
                    gate_score >= args.min_score
                    and modal_scaffold
                    and modal_count / args.top_k >= args.min_consensus
                )
                if gate_pass:
                    scaffold_hypotheses = [
                        (candidate_scaffold, count)
                        for candidate_scaffold, count in scaffold_votes
                        if candidate_scaffold
                    ]
                    evidence_block = build_hierarchical_evidence(
                        scaffold_hypotheses,
                        spectra,
                        modalities,
                        nmr_similarity_scores,
                        nmr_neighbor_indices,
                        target_smiles,
                    )
                    if scaffold and scaffold in candidate_scaffolds:
                        evidence_state, top_scaffold_hypothesis = "reliable", scaffold
                        reliable_count += 1
                    else:
                        evidence_state = "unreliable"
                        top_scaffold_hypothesis = scaffold_hypotheses[0][0]
                        unreliable_count += 1
                else:
                    # gate failed: candidate hard-negative distractor (a retrieved near-miss scaffold)
                    scaffold_vote_counts = dict(scaffold_votes)
                    distractor_scaffold = next(
                        (
                            candidate_scaffold
                            for candidate_scaffold in candidate_scaffolds
                            if candidate_scaffold != scaffold
                        ),
                        "",
                    )
                    if (
                        distractor_scaffold
                        and random_generator.random() < args.distractor_fraction
                    ):
                        scaffold_hypotheses = [
                            (
                                distractor_scaffold,
                                scaffold_vote_counts.get(distractor_scaffold, 1),
                            )
                        ]
                        evidence_block = build_hierarchical_evidence(
                            scaffold_hypotheses,
                            spectra,
                            modalities,
                            nmr_similarity_scores,
                            nmr_neighbor_indices,
                            target_smiles,
                        )
                        evidence_state = "unreliable"
                        top_scaffold_hypothesis = distractor_scaffold
                        distractor_count += 1
        if evidence_state == "none":
            no_evidence_count += 1
        spectra_text = strip_answer_schema(prompt)
        rendered_evidence = (
            "\n\n" + evidence_block if evidence_block else ""
        )
        evidence_conditioned_prompt = (
            spectra_text
            + rendered_evidence
            + "\n\n"
            + COARSE_TO_FINE_INSTRUCTION
        )
        output_handle.write(
            json.dumps(
                {
                    "system": SYSTEM_PROMPT,
                    "conversations": [
                        {"from": "human", "value": evidence_conditioned_prompt},
                        {
                            "from": "gpt",
                            "value": build_evidence_conditioned_target(
                                scaffold,
                                target_substituent_groups,
                                target_smiles,
                                evidence_state,
                                top_scaffold_hypothesis,
                            ),
                        },
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        if (row_index + 1) % 500 == 0:
            evidence_conditioned_count = (
                reliable_count + unreliable_count + distractor_count
            )
            print(
                f"[rc] {row_index + 1}/{len(rows)} ok={valid_record_count} "
                f"hinted={evidence_conditioned_count} "
                f"(rel={reliable_count} unrel={unreliable_count} "
                f"distract={distractor_count} none={no_evidence_count})",
                flush=True,
            )
    output_handle.close()
    evidence_conditioned_count = reliable_count + unreliable_count + distractor_count
    print(f"[done] {len(rows)} rows; valid_label={valid_record_count}; hinted {evidence_conditioned_count} "
          f"({100*evidence_conditioned_count/max(valid_record_count,1):.0f}%) = reliable {reliable_count} + unreliable {unreliable_count} + "
          f"distractor {distractor_count}; none {no_evidence_count}; "
          f"out={output_directory}/{args.tag}_case.jsonl",
          flush=True)


if __name__ == "__main__":
    main()
