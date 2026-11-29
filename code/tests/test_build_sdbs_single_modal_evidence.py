from __future__ import annotations

import numpy as np

from specrag.workflows import sdbs_evidence
from specrag.retrieval.spectral import recall_reference_indices


def test_top_indices_excludes_exact_structure_and_sorts_descending():
    scores = np.asarray([0.1, 0.9, 0.8, 0.7], dtype=np.float32)
    excluded = np.asarray([False, True, False, False])
    assert recall_reference_indices(scores, excluded, 2) == [2, 3]


def test_functional_group_consensus_applies_fraction_and_query_gate():
    matches = {
        "a": {"alcohol": True, "arene": True},
        "b": {"alcohol": True, "arene": True},
        "c": {"alcohol": True, "arene": False},
        "d": {"alcohol": False, "arene": True},
    }
    groups = sdbs_evidence.functional_group_consensus(
        matches,
        matches.__getitem__,
        lambda name: name != "arene",
        0.5,
    )
    assert groups == [("alcohol", 3, 4)]


def test_abstaining_evidence_avoids_single_modality_scaffold_claim():
    block = sdbs_evidence.render_abstaining_evidence(
        "ir",
        [("alcohol", 6, 10)],
        None,
        [],
        ["O-H/N-H", "C-O (alcohol/ether)"],
    )
    assert "query compound is excluded" in block
    assert "not reliably inferred from IR-only evidence" in block
    assert "alcohol (6/10)" in block
    assert "IR bands O-H/N-H, C-O (alcohol/ether)" in block


def test_abstaining_evidence_supports_combined_ir_ms_evidence():
    block = sdbs_evidence.render_abstaining_evidence(
        "ir_ms",
        [("carbonyl", 8, 10)],
        180.0,
        ["18 Da"],
        ["C=O"],
    )
    assert "not reliably inferred from IR/MS evidence" in block
    assert "carbonyl (8/10)" in block
    assert "heaviest observed ion ~ 180 Da" in block
