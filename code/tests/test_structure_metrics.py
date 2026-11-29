from specrag.eval.structure_metrics import METRIC_KEYS, compute_metrics


def test_identical_molecule_is_perfect():
    m = compute_metrics("c1ccccc1", "c1ccccc1")
    assert set(METRIC_KEYS).issubset(m)
    assert m["validity"] == 1.0
    assert m["exact_match"] == 1.0
    assert m["tanimoto"] == 1.0
    assert m["mces_similarity"] == 1.0
    assert m["mces"] == 0.0
    assert m["fraggle"] == 1.0
    assert m["functional_group"] == 1.0
    assert m["approx_match_rate"] == 1.0
    assert m["acceptable_match_rate"] == 1.0


def test_different_molecules_not_exact():
    m = compute_metrics("CCO", "c1ccccc1")
    assert m["validity"] == 1.0
    assert m["exact_match"] == 0.0
    assert m["tanimoto"] < 1.0
    assert m["mces_similarity"] < 1.0


def test_invalid_prediction_is_invalid():
    m = compute_metrics("this_is_not_smiles", "c1ccccc1")
    assert m["validity"] == 0.0
    assert m["exact_match"] == 0.0
    assert m["tanimoto"] == 0.0


def test_invalid_label_returns_zeros_but_validity_of_pred():
    m = compute_metrics("c1ccccc1", "")
    assert m["validity"] == 1.0  # pred parsed
    assert m["exact_match"] == 0.0
