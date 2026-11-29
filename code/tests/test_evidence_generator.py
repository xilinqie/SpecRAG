from specrag.chem.ranges import classify_c_shift, classify_h_shift, classify_hsqc_pair, classify_ir_peak
from specrag.data.msd import MoleculeRecord
from specrag.evidence.generator import generate_evidence_nodes, generate_query_evidence


def test_spectroscopy_range_classifiers_are_interpretable():
    assert "aromatic_h" in classify_h_shift(7.2)
    assert "carbonyl_c" in classify_c_shift(170.0)
    assert "carbonyl" in classify_ir_peak(1720.0)
    assert "aromatic_ch_relation" in classify_hsqc_pair(7.2, 128.0)


def test_generate_evidence_nodes_builds_peak_relation_and_motif_nodes():
    record = MoleculeRecord(
        mol_id=7,
        smiles="O=Cc1ccccc1",
        canonical_smiles="O=Cc1ccccc1",
        molecular_formula="C7H6O",
        spectra={
            "h_nmr": {"peaks": [{"centroid": 7.2, "nH": 1}]},
            "c_nmr": {"peaks": [{"delta (ppm)": 128.0, "intensity": 1.0}]},
            "hsqc": {"peaks": [{"1H_centroid": 7.2, "13C_centroid": 128.0, "nH": 1}]},
            "ir": {"peaks": [{"position": 1720.0, "intensity": 1.0}]},
            "msms_positive_20ev": {
                "peaks": [[106.0, 100.0]],
                "fragments": [["106.0", "C7H6O"]],
                "energy": "20ev",
                "polarity": "positive",
            },
        },
        source_path="fixture",
        row_index=0,
        split="train",
    )

    nodes = generate_evidence_nodes(record)
    kinds = {node.kind for node in nodes}
    labels = {node.label for node in nodes}

    assert "peak" in kinds
    assert "relation" in kinds
    assert "aromatic_ch_relation" in labels
    assert "carbonyl" in labels
    assert any(node.source_peak_ids for node in nodes if node.kind != "peak")
    assert all(node.features.get("split") == "train" for node in nodes if node.source_mol_ids)


def test_generate_query_evidence_omits_target_structure_labels():
    nodes = generate_query_evidence(
        {
            "h_nmr": {"peaks": [{"centroid": 7.2, "nH": 1}]},
            "hsqc": {"peaks": [{"1H_centroid": 7.2, "13C_centroid": 128.0, "nH": 1}]},
        }
    )

    assert "candidate_molecule" not in {node.kind for node in nodes}
    assert "rdkit_functional_group" not in {node.kind for node in nodes}
