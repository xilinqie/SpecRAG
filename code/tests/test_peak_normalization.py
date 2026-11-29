import numpy as np

from specrag.data.peaks import (
    PeakObservation,
    extract_ir_peaks,
    normalize_c_nmr_peaks,
    normalize_h_nmr_peaks,
    normalize_hsqc_peaks,
    normalize_msms_peaks,
)
from specrag.evidence.schema import EvidenceLevel, EvidenceNode


def test_peak_observation_round_trip():
    peak = PeakObservation(
        modality="h_nmr",
        position=7.26,
        intensity=0.8,
        width=0.03,
        source_column="h_nmr_peaks",
    )

    payload = peak.to_dict()

    assert payload["modality"] == "h_nmr"
    assert payload["position"] == 7.26


def test_evidence_node_has_stable_text():
    node = EvidenceNode(
        node_id="n1",
        level=EvidenceLevel.MOTIF,
        kind="functional_group",
        label="arene",
        text="Functional group evidence: arene",
        confidence=0.9,
        source_peak_ids=["p1"],
        source_mol_ids=[3],
    )

    assert "arene" in node.embedding_text()


def test_normalize_1h_nmr_preserves_multiplicity_metadata():
    peaks = normalize_h_nmr_peaks(
        [{"centroid": 7.21, "nH": 2, "category": "d", "rangeMax": 7.25, "rangeMin": 7.18}],
        row_index=5,
    )

    assert peaks[0].modality == "h_nmr"
    assert peaks[0].position == 7.21
    assert peaks[0].intensity == 2
    assert peaks[0].metadata["category"] == "d"
    assert peaks[0].metadata["row_index"] == 5


def test_normalize_13c_nmr_uses_delta_and_width():
    peaks = normalize_c_nmr_peaks(
        [{"delta (ppm)": 170.2, "intensity": 0.6, "width (ppm)": 0.02}]
    )

    assert peaks[0].modality == "c_nmr"
    assert peaks[0].position == 170.2
    assert peaks[0].width == 0.02


def test_normalize_hsqc_uses_pair_centroids():
    peaks = normalize_hsqc_peaks(
        [{"1H_centroid": 7.2, "13C_centroid": 128.4, "nH": 1}]
    )

    assert peaks[0].modality == "hsqc"
    assert peaks[0].position == 7.2
    assert peaks[0].paired_position == 128.4


def test_normalize_msms_links_fragment_by_mz():
    peaks = normalize_msms_peaks(
        [[204.1, 100.0]],
        fragments=[["204.1", "C7H8O"]],
        energy="20ev",
        polarity="positive",
    )

    assert peaks[0].modality == "msms"
    assert peaks[0].position == 204.1
    assert peaks[0].fragment == "C7H8O"
    assert peaks[0].metadata["energy"] == "20ev"
    assert peaks[0].metadata["polarity"] == "positive"


def test_extract_ir_peaks_returns_wavenumber_positions():
    x = np.linspace(4000, 400, 200)
    y = np.exp(-0.5 * ((x - 1720) / 20) ** 2)

    peaks = extract_ir_peaks(y, prominence=0.1)

    assert peaks
    assert any(abs(peak.position - 1720) < 40 for peak in peaks)
