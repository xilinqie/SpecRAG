from specrag.evidence.schema import EvidenceLevel, EvidenceNode
from specrag.index.builder import build_evidence_tree
from specrag.index.store import build_lexical_index, load_tree, save_tree
from specrag.index.tree import EvidenceEdge, EvidenceTree


def _node(node_id, level, kind, label, **kwargs):
    return EvidenceNode(
        node_id=node_id,
        level=level,
        kind=kind,
        label=label,
        text=label,
        confidence=kwargs.pop("confidence", 1.0),
        **kwargs,
    )


def test_evidence_tree_navigation_and_chains():
    peak = _node("p1", EvidenceLevel.PEAK, "peak", "h_nmr:7.2")
    motif = _node("m1", EvidenceLevel.MOTIF, "motif", "aromatic_ch_relation")
    abstract = _node("a1", EvidenceLevel.ABSTRACT, "abstract", "nmr_family:aromatic_ch")
    tree = EvidenceTree(
        nodes={node.node_id: node for node in [peak, motif, abstract]},
        edges=[
            EvidenceEdge(parent_id="m1", child_id="p1", relation_type="supports"),
            EvidenceEdge(parent_id="a1", child_id="m1", relation_type="abstracts"),
        ],
    )

    assert tree.parents("p1") == ["m1"]
    assert tree.children("a1") == ["m1"]
    assert [node.node_id for node in tree.evidence_chains("p1", max_depth=3)[0]] == ["p1", "m1", "a1"]


def test_build_evidence_tree_adds_abstract_parents():
    nodes = [
        _node("p1", EvidenceLevel.PEAK, "peak", "hsqc:7.2/128", features={"modality": "hsqc"}),
        _node("r1", EvidenceLevel.RELATION, "relation", "aromatic_ch_relation", source_peak_ids=["p1"]),
        _node("c1", EvidenceLevel.CANDIDATE, "candidate_molecule", "candidate:1", source_mol_ids=[1]),
    ]

    tree = build_evidence_tree(nodes)

    assert any(node.kind == "abstract" for node in tree.nodes.values())
    assert tree.parents("r1")


def test_save_load_round_trip_and_lexical_index(tmp_path):
    tree = build_evidence_tree([
        _node("m1", EvidenceLevel.MOTIF, "functional_hint", "carbonyl", features={"modality": "ir", "position": 1720})
    ])

    save_tree(tree, tmp_path)
    loaded = load_tree(tmp_path)
    lexical = build_lexical_index(loaded)

    assert set(loaded.nodes) == set(tree.nodes)
    assert "carbonyl" in lexical
    assert "ir" in lexical
