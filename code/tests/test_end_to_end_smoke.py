import numpy as np
import pandas as pd

from specrag.data.msd import iter_msd_records
from specrag.evidence.generator import generate_evidence_nodes
from specrag.evidence.renderer import render_hierarchical_evidence
from specrag.index.builder import build_evidence_tree
from specrag.prompt.spectrallm import build_spectrallm_prompt
from specrag.retrieval.retriever import retrieve_evidence


def test_end_to_end_smoke_renders_prompt_without_candidate_leakage(tmp_path):
    path = tmp_path / "tiny.parquet"
    pd.DataFrame(
        [
            {
                "smiles": "c1ccccc1",
                "molecular_formula": "C6H6",
                "h_nmr_peaks": np.array([{"centroid": 7.2, "nH": 6}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 128.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.2, "13C_centroid": 128.0}], dtype=object),
            },
            {
                "smiles": "Cc1ccccc1",
                "molecular_formula": "C7H8",
                "h_nmr_peaks": np.array([{"centroid": 7.15, "nH": 5}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 129.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.15, "13C_centroid": 129.0}], dtype=object),
            },
        ]
    ).to_parquet(path)

    records = list(iter_msd_records([path]))
    record = records[0]
    tree = build_evidence_tree([node for item in records for node in generate_evidence_nodes(item)])
    result = retrieve_evidence(record.spectra, tree, exclude_mol_ids=[record.mol_id])
    evidence = render_hierarchical_evidence(result)
    prompt = build_spectrallm_prompt(record.spectra, evidence_text=evidence)

    assert "[HIERARCHICAL EVIDENCE]" in prompt
    assert record.canonical_smiles not in evidence
    assert any(node.source_peak_ids for chain in result.chains for node in chain.nodes)
