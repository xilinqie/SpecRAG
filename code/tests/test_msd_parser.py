import numpy as np
import pandas as pd

from specrag.data.msd import iter_msd_records
from specrag.data.splits import assign_splits


def make_tiny_msd_parquet(tmp_path):
    path = tmp_path / "tiny.parquet"
    df = pd.DataFrame(
        [
            {
                "smiles": "CCO",
                "molecular_formula": "C2H6O",
                "h_nmr_peaks": np.array([{"centroid": 1.2, "nH": 3}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 58.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array(
                    [{"1H_centroid": 1.2, "13C_centroid": 58.0, "nH": 3}],
                    dtype=object,
                ),
                "ir_spectra": np.zeros(32),
                "msms_cfmid_positive_20ev": [[46.0, 100.0]],
                "msms_cfmid_fragments_positive": [["46.0", "C2H6O"]],
            },
            {
                "smiles": "OCC",
                "molecular_formula": "C2H6O",
                "h_nmr_peaks": np.array([{"centroid": 3.6, "nH": 2}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 18.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([], dtype=object),
                "ir_spectra": np.zeros(32),
                "msms_cfmid_positive_20ev": [[31.0, 60.0]],
                "msms_cfmid_fragments_positive": [["31.0", "CH3O"]],
            },
        ]
    )
    df.to_parquet(path)
    return path


def test_iter_msd_records_normalizes_columns(tmp_path):
    path = make_tiny_msd_parquet(tmp_path)

    records = list(iter_msd_records([path]))

    assert records[0].mol_id == 0
    assert records[0].smiles == "CCO"
    assert "h_nmr" in records[0].spectra
    assert "hsqc" in records[0].spectra
    assert records[0].spectra["msms_positive_20ev"]["energy"] == "20ev"
    assert records[0].spectra["msms_positive_20ev"]["polarity"] == "positive"


def test_assign_splits_keeps_same_canonical_smiles_together(tmp_path):
    records = list(iter_msd_records([make_tiny_msd_parquet(tmp_path)]))

    split_df = assign_splits(records, seed=1, ratios=(0.5, 0.25, 0.25))

    assert split_df["split"].nunique() == 1
    assert set(split_df["canonical_smiles"]) == {"CCO"}
