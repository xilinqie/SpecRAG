import numpy as np

from specrag.chem.spectral_match import (
    MODALITY_AXES,
    gaussian_histogram,
    match_hsqc_sets,
    match_shift_sets,
    peak_histogram,
    shift_similarity,
    spectral_entropy_similarity,
)


def test_gaussian_histogram_shape_and_normalization():
    vec = gaussian_histogram([1.2, 7.2], "H", dim=128)
    assert vec.shape == (128,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5


def test_gaussian_histogram_empty_is_zero_vector():
    vec = gaussian_histogram([], "C", dim=64)
    assert vec.shape == (64,)
    assert not vec.any()


def test_match_shift_sets_recovers_obvious_assignment():
    score, assignment = match_shift_sets([10.0, 130.0], [129.5, 10.2], sigma=2.0)
    # 10.0 pairs with 10.2 (index 1); 130.0 pairs with 129.5 (index 0).
    assert dict(assignment) == {0: 1, 1: 0}
    assert score > 0.8


def test_match_shift_sets_handles_empty():
    assert match_shift_sets([], [1.0])[0] == 0.0
    assert match_shift_sets([], [])[0] == 1.0


def test_shift_similarity_decreases_with_distance():
    assert shift_similarity(100.0, 100.0, "C") == 1.0
    assert shift_similarity(100.0, 110.0, "C") < shift_similarity(100.0, 102.0, "C")


def test_gaussian_histogram_matches_peak_histogram_on_nucleus_axis():
    lo, hi, sigma = -10.0, 230.0, 2.0  # NUCLEUS_RANGES["C"]
    shifts = [20.0, 130.0]
    assert np.allclose(
        gaussian_histogram(shifts, "C", dim=128),
        peak_histogram(shifts, lo, hi, sigma, dim=128),
    )


def test_peak_histogram_ir_axis_shape_and_norm():
    lo, hi, sigma = MODALITY_AXES["ir"]
    vec = peak_histogram([1700.0, 2900.0], lo, hi, sigma, dim=256)
    assert vec.shape == (256,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    assert not peak_histogram([], lo, hi, sigma, dim=256).any()


def test_match_hsqc_sets_identical_sets_score_high_and_self_consistent():
    pairs = [(4.47, 33.71), (7.31, 128.81)]
    score = match_hsqc_sets(pairs, pairs)
    assert score > 0.9
    # a shifted set scores strictly lower
    shifted = [(4.47, 60.0), (7.31, 128.81)]
    assert match_hsqc_sets(pairs, shifted) < score


def test_match_hsqc_sets_handles_empty():
    assert match_hsqc_sets([], [(1.0, 2.0)]) == 0.0
    assert match_hsqc_sets([], []) == 1.0


def test_peak_histogram_intensity_weighting_changes_encoding():
    mz = [100.0, 200.0]
    flat = peak_histogram(mz, 0.0, 1000.0, 3.0, dim=256)
    weighted = peak_histogram(mz, 0.0, 1000.0, 3.0, dim=256, weights=[0.1, 1.0])
    # with a dominant second peak the encodings must differ (intensity is used)
    assert not np.allclose(flat, weighted)
    # mismatched weights length falls back to unit weights (== flat)
    assert np.allclose(peak_histogram(mz, 0.0, 1000.0, 3.0, dim=256, weights=[1.0]), flat)


def test_spectral_entropy_identical_is_one_disjoint_is_zero():
    mz = [80.0, 91.0, 150.0]
    inten = [0.2, 1.0, 0.5]
    assert spectral_entropy_similarity(mz, inten, mz, inten) > 0.999
    assert spectral_entropy_similarity([80.0, 91.0], [1.0, 1.0], [300.0, 400.0], [1.0, 1.0]) < 1e-6


def test_spectral_entropy_uses_intensities():
    # same m/z peaks, different intensity patterns -> similarity strictly below 1
    mz = [80.0, 91.0, 150.0]
    sim = spectral_entropy_similarity(mz, [1.0, 0.1, 0.1], mz, [0.1, 0.1, 1.0])
    assert 0.0 < sim < 1.0


def test_spectral_entropy_handles_empty():
    assert spectral_entropy_similarity([], [], [100.0], [1.0]) == 0.0
    assert spectral_entropy_similarity([], [], [], []) == 1.0
