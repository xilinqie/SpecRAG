"""Create a tiny MSD-like parquet for CLI smoke testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "aligned_chunk_0.parquet"
    pd.DataFrame(
        [
            {
                "smiles": "c1ccccc1",
                "molecular_formula": "C6H6",
                "h_nmr_peaks": np.array([{"centroid": 7.2, "nH": 6}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 128.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.2, "13C_centroid": 128.0}], dtype=object),
                "ir_spectra": np.zeros(64),
            },
            {
                "smiles": "Cc1ccccc1",
                "molecular_formula": "C7H8",
                "h_nmr_peaks": np.array([{"centroid": 7.15, "nH": 5}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 129.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.15, "13C_centroid": 129.0}], dtype=object),
                "ir_spectra": np.zeros(64),
            },
        ]
    ).to_parquet(path)
    print(path)


if __name__ == "__main__":
    main()
