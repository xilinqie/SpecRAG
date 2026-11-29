from __future__ import annotations

import numpy as np
import pytest

from specrag.workflows import sdbs_evaluation
from specrag.retrieval.spectral import recall_reference_indices


def test_modality_sets_include_all_two_spectrum_pairs():
    assert sdbs_evaluation.MODALITY_SETS["nmr_ir"] == ("c", "h", "ir")
    assert sdbs_evaluation.MODALITY_SETS["nmr_ms"] == ("c", "h", "ms")
    assert sdbs_evaluation.MODALITY_SETS["ir_ms"] == ("ir", "ms")


def make_row(sample_id: str, completion_index: int) -> dict:
    return {
        "sample_id": sample_id,
        "completion_index": completion_index,
        "label": "##SMILES: C",
        "prompt": "prompt",
        "predict": "##SMILES: C",
    }


def test_group_candidates_validates_completion_order():
    rows = [make_row("a", 0), make_row("a", 1), make_row("b", 0), make_row("b", 1)]
    assert [
        group[0]["sample_id"]
        for group in sdbs_evaluation.group_candidates(rows, 2)
    ] == ["a", "b"]
    rows[1]["completion_index"] = 3
    with pytest.raises(ValueError, match="completion indices"):
        sdbs_evaluation.group_candidates(rows, 2)


def test_select_reranked_candidate_uses_consensus_plus_neighbor_agreement():
    assert (
        sdbs_evaluation.select_reranked_candidate(
            [0.8, 0.5],
            [0.1, 0.4],
            2.0,
        )
        == 1
    )


def test_top_references_masks_exact_structure():
    scores = np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    excluded = np.asarray([True, False, False, False])
    assert recall_reference_indices(scores, excluded, 2) == [1, 2]
