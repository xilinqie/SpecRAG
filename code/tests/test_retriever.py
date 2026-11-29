from specrag.data.msd import MoleculeRecord
from specrag.evidence.generator import generate_evidence_nodes
from specrag.index.builder import build_evidence_tree
from specrag.retrieval.retriever import retrieve_evidence
from specrag.retrieval.scoring import score_node_pair, score_peak_match, score_relation_match


def _record(mol_id, smiles, h=7.2, c=128.0, label="aromatic"):
    return MoleculeRecord(
        mol_id=mol_id,
        smiles=smiles,
        canonical_smiles=smiles,
        molecular_formula=None,
        spectra={
            "h_nmr": {"peaks": [{"centroid": h, "nH": 1}]},
            "c_nmr": {"peaks": [{"delta (ppm)": c, "intensity": 1.0}]},
            "hsqc": {"peaks": [{"1H_centroid": h, "13C_centroid": c, "nH": 1}]},
        },
        source_path="fixture",
        row_index=mol_id,
        split="train",
    )


def test_scoring_prefers_matching_relations():
    tree = build_evidence_tree(generate_evidence_nodes(_record(1, "c1ccccc1")))
    relation = next(node for node in tree.nodes.values() if node.kind == "relation")
    same = score_relation_match(relation, relation)

    assert same.score > 0.9
    assert same.reasons


def test_peak_and_label_scoring_are_explainable():
    tree = build_evidence_tree(generate_evidence_nodes(_record(1, "c1ccccc1")))
    peak = next(node for node in tree.nodes.values() if node.kind == "peak" and node.features.get("modality") == "hsqc")
    label = next(node for node in tree.nodes.values() if node.label == "aromatic_ch_relation")

    assert score_peak_match(peak, peak, tolerance=0.1).score > 0.9
    assert score_node_pair(label, label).score > 0.9


def test_retrieve_evidence_ranks_aromatic_chain_for_aromatic_query():
    aromatic = generate_evidence_nodes(_record(1, "c1ccccc1", 7.2, 128.0))
    aliphatic = generate_evidence_nodes(_record(2, "CCCC", 1.2, 30.0))
    tree = build_evidence_tree(aromatic + aliphatic)

    result = retrieve_evidence(
        {"h_nmr": {"peaks": [{"centroid": 7.2, "nH": 1}]}, "hsqc": {"peaks": [{"1H_centroid": 7.2, "13C_centroid": 128.0}]}},
        tree,
        exclude_mol_ids=[99],
    )

    assert result.chains
    assert any("aromatic" in " ".join(node.label for node in chain.nodes) for chain in result.chains)
    assert result.motif_votes.get("aromatic_ch_relation", 0) > 0


def test_retrieve_evidence_excludes_same_canonical_smiles():
    query_record = _record(1, "c1ccccc1", 7.2, 128.0)
    duplicate = _record(3, "c1ccccc1", 7.2, 128.0)
    related = _record(4, "Cc1ccccc1", 7.15, 129.0)
    tree = build_evidence_tree(
        generate_evidence_nodes(query_record)
        + generate_evidence_nodes(duplicate)
        + generate_evidence_nodes(related)
    )

    result = retrieve_evidence(
        query_record.spectra,
        tree,
        exclude_mol_ids=[query_record.mol_id],
        exclude_canonical_smiles=[query_record.canonical_smiles],
    )

    assert "3" not in result.candidate_support
    assert "4" in result.candidate_support
    assert all(3 not in node.source_mol_ids for chain in result.chains for node in chain.nodes)
