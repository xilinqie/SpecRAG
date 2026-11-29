"""Spectroscopy matching primitives ported from NMR-Solver.

- ``gaussian_histogram`` mirrors NMR-Solver ``set2vec``: a Gaussian-smoothed,
  fixed-length encoding of an NMR shift set for fast vector-similarity recall.
- ``peak_histogram`` is the same encoding over an arbitrary axis (IR/Raman
  wavenumbers, UV energies, MS m/z), used to extend recall to non-NMR modalities.
- ``match_shift_sets`` mirrors NMR-Solver ``set_match_score_weighted``: an optimal
  bipartite (Hungarian) assignment between two 1D shift sets, returning both a
  normalized similarity score and the explicit peak-to-peak assignment.
- ``match_hsqc_sets`` extends that Hungarian match to 2D HSQC ``(1H, 13C)``
  cross-peaks (separate per-axis sigmas).
- ``spectral_entropy_similarity`` scores MS/MS spectra with intensity-aware spectral
  entropy (Li et al., Nat. Methods 2021) — the field-standard upgrade over the plain,
  intensity-ignoring cosine. MS peak intensities are load-bearing and must not be discarded.

Assignment minimizes total squared shift distance (robust, no underflow); the
returned score is the Gaussian similarity of that assignment, normalized by
``sqrt(|x| * |y|)`` as in NMR-Solver.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

# nucleus -> (range_lo, range_hi, sigma); values follow NMR-Solver set2vec defaults.
NUCLEUS_RANGES: dict[str, tuple[float, float, float]] = {
    "H": (-1.0, 15.0, 0.3),
    "C": (-10.0, 230.0, 2.0),
}

# non-NMR modality -> (axis_lo, axis_hi, sigma) for peak_histogram recall encoding.
MODALITY_AXES: dict[str, tuple[float, float, float]] = {
    "ir": (400.0, 4000.0, 25.0),
    "raman": (400.0, 4000.0, 25.0),
    "uv": (1.0, 15.0, 0.2),
    "ms": (0.0, 1000.0, 3.0),
}


def _clean(shifts) -> np.ndarray:
    return np.asarray([s for s in shifts if s is not None], dtype=float)


def peak_histogram(peaks, lo: float, hi: float, sigma: float, dim: int = 256, normalize: bool = True, weights=None) -> np.ndarray:
    """Gaussian-smoothed fixed-length encoding of a peak set over ``[lo, hi]``.

    The modality-agnostic generalization of ``set2vec``: works for IR/Raman
    wavenumbers, UV energies, or MS m/z by passing the appropriate axis. When
    ``weights`` (per-peak, e.g. sqrt-transformed intensities) is given each peak's
    Gaussian bump is scaled by it; this keeps MS/IR intensities (which are
    load-bearing) rather than discarding them. Falls back to unit weights if the
    length does not match the cleaned peaks.
    """
    values = _clean(peaks)
    grid = np.linspace(lo, hi, dim)
    if values.size == 0:
        return np.zeros(dim, dtype=np.float32)
    bumps = np.exp(-0.5 * ((values[:, None] - grid[None, :]) / sigma) ** 2)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.shape[0] == values.shape[0]:
            bumps = w[:, None] * bumps
    vec = bumps.sum(axis=0)
    if normalize:
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
    return vec.astype(np.float32)


def gaussian_histogram(shifts, nucleus: str, dim: int = 128, normalize: bool = True) -> np.ndarray:
    """Encode a set of NMR shifts as a Gaussian-smoothed fixed-length vector (set2vec)."""
    lo, hi, sigma = NUCLEUS_RANGES[nucleus]
    return peak_histogram(shifts, lo, hi, sigma, dim=dim, normalize=normalize)


def match_shift_sets(observed, reference, sigma: float = 2.0):
    """Return ``(score, assignment)`` for the optimal matching between two shift sets.

    ``assignment`` is a list of ``(observed_index, reference_index)`` pairs (size
    ``min(len, len)``); ``score`` is the normalized Gaussian set-match score in [0, 1].
    """
    obs = _clean(observed)
    ref = _clean(reference)
    if obs.size == 0 or ref.size == 0:
        return (1.0 if obs.size == 0 and ref.size == 0 else 0.0), []
    cost = (obs[:, None] - ref[None, :]) ** 2
    row_ind, col_ind = linear_sum_assignment(cost)
    diffs = obs[row_ind] - ref[col_ind]
    score = float(np.exp(-0.5 * (diffs / sigma) ** 2).sum() / np.sqrt(obs.size * ref.size))
    return score, list(zip(row_ind.tolist(), col_ind.tolist()))


def _clean_pairs(pairs) -> np.ndarray:
    out = [
        (float(h), float(c))
        for hc in pairs
        if hc is not None and len(hc) == 2 and hc[0] is not None and hc[1] is not None
        for h, c in [hc]
    ]
    return np.asarray(out, dtype=float).reshape(-1, 2)


def match_hsqc_sets(observed, reference, sigma_h: float = 0.3, sigma_c: float = 2.0) -> float:
    """Normalized Gaussian set-match score in [0, 1] between two HSQC peak sets.

    Each peak is a ``(1H, 13C)`` cross-peak. Cost is the squared 2D distance with
    per-axis sigmas; the optimal (Hungarian) assignment is scored and normalized by
    ``sqrt(|x| * |y|)`` exactly like :func:`match_shift_sets`.
    """
    obs = _clean_pairs(observed)
    ref = _clean_pairs(reference)
    if obs.shape[0] == 0 or ref.shape[0] == 0:
        return 1.0 if obs.shape[0] == 0 and ref.shape[0] == 0 else 0.0
    dh = (obs[:, None, 0] - ref[None, :, 0]) / sigma_h
    dc = (obs[:, None, 1] - ref[None, :, 1]) / sigma_c
    cost = dh ** 2 + dc ** 2
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.exp(-0.5 * cost[row_ind, col_ind]).sum() / np.sqrt(obs.shape[0] * ref.shape[0]))


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum()) if p.size else 0.0


def _entropy_weight(intensities: np.ndarray) -> np.ndarray:
    """Entropy-dependent intensity weighting from Li et al. (Nat. Methods 2021).

    Reweights (never discards) intensities: when spectral entropy S < 3, raise
    intensities to the power ``0.25 * (1 + S)`` and renormalize; otherwise use the
    normalized intensities as-is. Down-weights spectra dominated by a few peaks.
    """
    total = float(intensities.sum())
    if total <= 0:
        return intensities
    p = intensities / total
    s = _entropy(p)
    if s < 3.0:
        weighted = intensities ** (0.25 * (1.0 + s))
        wt = float(weighted.sum())
        return weighted / wt if wt > 0 else weighted
    return p


def spectral_entropy_similarity(mz_a, int_a, mz_b, int_b, tol: float = 0.05) -> float:
    """Spectral-entropy similarity in [0, 1] between two MS/MS spectra.

    Implements Li et al. (Nat. Methods 2021): intensities are entropy-weighted (never
    discarded), peaks aligned by binning m/z at resolution ``tol``, and similarity is
    ``1 - (2*S_AB - S_A - S_B) / ln(4)`` over the sum-normalized spectra (a normalized
    Jensen-Shannon form). 1.0 for identical, 0.0 for disjoint; empty-vs-empty is 1.0.
    This is the field-standard replacement for plain intensity-ignoring cosine.
    """
    a_mz, b_mz = _clean(mz_a), _clean(mz_b)
    if a_mz.size == 0 or b_mz.size == 0:
        return 1.0 if a_mz.size == 0 and b_mz.size == 0 else 0.0
    a_in = np.asarray(int_a, dtype=float)
    b_in = np.asarray(int_b, dtype=float)
    if a_in.shape[0] != a_mz.shape[0]:
        a_in = np.ones(a_mz.shape[0])
    if b_in.shape[0] != b_mz.shape[0]:
        b_in = np.ones(b_mz.shape[0])

    bins_a: dict[int, float] = {}
    bins_b: dict[int, float] = {}
    for m, i in zip(a_mz, a_in):
        key = int(round(float(m) / tol))
        bins_a[key] = bins_a.get(key, 0.0) + max(float(i), 0.0)
    for m, i in zip(b_mz, b_in):
        key = int(round(float(m) / tol))
        bins_b[key] = bins_b.get(key, 0.0) + max(float(i), 0.0)

    ka, kb = list(bins_a), list(bins_b)
    wa = _entropy_weight(np.asarray([bins_a[k] for k in ka], dtype=float))
    wb = _entropy_weight(np.asarray([bins_b[k] for k in kb], dtype=float))
    da = {k: float(v) for k, v in zip(ka, wa)}
    db = {k: float(v) for k, v in zip(kb, wb)}

    union = set(ka) | set(kb)
    pa = np.asarray([da.get(k, 0.0) for k in union], dtype=float)
    pb = np.asarray([db.get(k, 0.0) for k in union], dtype=float)
    sa, sb = float(pa.sum()), float(pb.sum())
    if sa <= 0 or sb <= 0:
        return 0.0
    pa /= sa
    pb /= sb
    pab = (pa + pb) / 2.0
    sim = 1.0 - (2.0 * _entropy(pab) - _entropy(pa) - _entropy(pb)) / np.log(4.0)
    return float(min(1.0, max(0.0, sim)))


def shift_similarity(a: float, b: float, nucleus: str) -> float:
    """Gaussian similarity in [0, 1] between two shifts of the same nucleus."""
    _, _, sigma = NUCLEUS_RANGES[nucleus]
    return float(np.exp(-0.5 * ((float(a) - float(b)) / sigma) ** 2))
