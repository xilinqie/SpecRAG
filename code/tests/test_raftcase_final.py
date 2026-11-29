from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from specrag.retrieval import spectral
from specrag.workflows import eval_case, raftcase


def test_final_workflows_default_to_paper_retrieval_configuration():
    raft_args = raftcase.parse_args(
        [
            "--base-jsonl", "train.jsonl",
            "--train-file", "reference.json",
            "--cache-dir", "cache",
            "--out-dir", "output",
            "--tag", "msd",
        ]
    )
    eval_args = eval_case.parse_args(
        [
            "--base-jsonl", "test.jsonl",
            "--train-file", "reference.json",
            "--cache-dir", "cache",
            "--out", "case.jsonl",
        ]
    )

    for args in (raft_args, eval_args):
        assert args.ref_limit == 700000
        assert args.recall == 150
        assert args.top_k == 5
        assert args.min_score == 0.5
        assert args.min_consensus == 0.4
    assert raft_args.conditioned_neighbors == 8
    assert raft_args.minimum_conditioned_references == 5
    assert eval_args.conditioned_k == 8
    assert eval_args.min_conditioned == 5


def test_top_indices_excluding_removes_every_exact_structure():
    scores = np.asarray([0.7, 0.99, 0.8, 0.6], dtype=float)
    reference_smiles = np.asarray(["CCO", "CC", "CC", "CCC"], dtype=object)

    selected = raftcase.recall_reference_indices_excluding_query(
        scores,
        reference_smiles,
        excluded_smiles="CC",
        count=3,
    )

    assert selected == [0, 3]


def test_final_prompt_helpers_preserve_hierarchy_and_answer_schema():
    block = raftcase.render_hierarchical_evidence(
        [("c1ccccc1", 4)],
        ["alcohol"],
        94.0,
        ["H2O (alcohol/acid)"],
        ["O-H/N-H"],
    )
    target = raftcase.build_evidence_conditioned_target(
        "c1ccccc1",
        ["alcohol"],
        "Oc1ccccc1",
        "reliable",
        "c1ccccc1",
    )

    assert "candidate core scaffold(s)" in block
    assert "likely substituents" in block
    assert target.startswith("[EVIDENCE: reliable]")
    assert target.endswith("##SMILES: Oc1ccccc1")


def test_evaluation_workflow_uses_named_reference_collections(
    tmp_path, monkeypatch
):
    class Series(list):
        def tolist(self):
            return list(self)

    base_jsonl = tmp_path / "base.jsonl"
    train_file = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    output = tmp_path / "evaluation.jsonl"
    base_jsonl.write_text(
        json.dumps({"prompt": "No spectra", "response": "##SMILES: C"}) + "\n",
        encoding="utf-8",
    )
    train_file.write_text("{}\n", encoding="utf-8")
    cache_dir.mkdir()
    args = SimpleNamespace(
        base_jsonl=base_jsonl,
        train_file=train_file,
        cache_dir=cache_dir,
        out=output,
        audit_out=None,
        ref_tag="test",
        ref_limit=1,
        recall=150,
        top_k=5,
        conditioned_k=8,
        min_conditioned=5,
        min_score=0.5,
        min_consensus=0.4,
        fg_fraction=0.4,
        limit=0,
    )
    reference_metadata = {
        "smiles": Series(["CC"]),
        "scaffold": Series([""]),
        "c_json": Series(["[]"]),
    }
    monkeypatch.setattr(eval_case, "parse_args", lambda: args)
    monkeypatch.setattr(
        spectral,
        "build_reference_database",
        lambda *_args, **_kwargs: (reference_metadata, {}),
    )

    eval_case.main()

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["system"] == raftcase.SYSTEM_PROMPT
    assert result["prompt"].endswith(raftcase.COARSE_TO_FINE_INSTRUCTION)
