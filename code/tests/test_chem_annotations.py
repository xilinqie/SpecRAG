from specrag.chem.annotations import (
    canonicalize_smiles,
    extract_brics_fragments,
    extract_murcko_scaffold,
    match_functional_groups,
    molecular_weight,
)


def test_functional_group_labels_cover_simple_examples():
    ethanol = match_functional_groups("CCO")
    acetone = match_functional_groups("CC(=O)C")
    benzonitrile = match_functional_groups("N#Cc1ccccc1")

    assert ethanol["alcohol"] == 1
    assert acetone["ketone"] == 1
    assert benzonitrile["arene"] == 1
    assert benzonitrile["nitrile"] == 1


def test_canonicalization_fragments_scaffold_and_weight():
    assert canonicalize_smiles("OCC") == "CCO"
    assert molecular_weight("CCO") > 40
    assert isinstance(extract_brics_fragments("CCOC(=O)c1ccccc1"), list)
    assert extract_murcko_scaffold("CCOC(=O)c1ccccc1") == "c1ccccc1"
