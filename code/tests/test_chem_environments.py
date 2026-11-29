from specrag.chem.environments import carbon_environments


def test_benzene_has_single_symmetric_aromatic_ch_environment():
    envs = carbon_environments("c1ccccc1")
    assert len(envs) == 1  # all six carbons are symmetry-equivalent
    env = envs[0]
    assert env.aromatic
    assert env.n_hydrogens == 1
    assert 110 < env.prior_c < 140


def test_acetone_separates_carbonyl_and_methyl_environments():
    envs = carbon_environments("CC(=O)C")
    assert len(envs) == 2  # carbonyl carbon + one (symmetric) methyl carbon
    priors = sorted(env.prior_c for env in envs)
    assert priors[0] < 60  # methyl ~25
    assert priors[1] > 150  # carbonyl ~195


def test_distinct_chemistry_yields_distinct_environment_strings():
    envs = carbon_environments("CCO")  # CH3 and CH2-O are inequivalent
    assert len(envs) == 2
    assert len({env.env for env in envs}) == 2
    assert {env.n_hydrogens for env in envs} == {2, 3}


def test_environment_string_is_deterministic():
    first = carbon_environments("Cc1ccccc1")
    second = carbon_environments("Cc1ccccc1")
    assert [env.env for env in first] == [env.env for env in second]
