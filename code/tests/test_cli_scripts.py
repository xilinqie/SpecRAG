import subprocess
import sys
import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def load_script(name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generation_profiles_default_to_paper_candidate_counts():
    module = load_script("vllm_generate_sdbs.py")
    common = [
        "--input", "input.jsonl",
        "--output-dir", "outputs",
        "--base", "Qwen3-32B",
        "--adapter", "specrag-lora",
    ]

    assert module.parse_args([*common, "--profile", "single"]).k == 1
    assert module.parse_args([*common, "--profile", "candidate"]).k == 20
    assert module.parse_args([*common, "--profile", "candidate", "--k", "10"]).k == 10


def test_cli_scripts_expose_help():
    root = Path(__file__).resolve().parents[1]
    scripts = [
        "01_prepare_msd_registry.py",
        "02_build_evidence_nodes.py",
        "03_build_hierarchical_index.py",
        "04_retrieve_evidence.py",
        "05_export_spectrallm_prompts.py",
        "07_prepare_jsonl_registry.py",
        "build_raftcase_dataset.py",
        "build_eval_caserag.py",
        "prepare_sdbs_sim2real.py",
        "evaluate_sdbs_predictions.py",
    ]
    for script in scripts:
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / script), "--help"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()


def test_retrieve_cli_exposes_same_smiles_exclusion():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "04_retrieve_evidence.py"), "--help"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--exclude-same-smiles" in result.stdout

def test_export_final_hierarchical_prompt(tmp_path):
    root = Path(__file__).resolve().parents[1]
    raw = tmp_path / "raw"
    registry = tmp_path / "registry.parquet"
    nodes = tmp_path / "nodes.parquet"
    index = tmp_path / "index"
    raw.mkdir()
    pd.DataFrame(
        [
            {
                "smiles": "c1ccccc1",
                "h_nmr_peaks": np.array([{"centroid": 7.2, "nH": 6}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 128.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.2, "13C_centroid": 128.0}], dtype=object),
            },
            {
                "smiles": "Cc1ccccc1",
                "h_nmr_peaks": np.array([{"centroid": 7.15, "nH": 5}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 129.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 7.15, "13C_centroid": 129.0}], dtype=object),
            },
            {
                "smiles": "CCCC",
                "h_nmr_peaks": np.array([{"centroid": 1.2, "nH": 3}], dtype=object),
                "c_nmr_peaks": np.array([{"delta (ppm)": 30.0, "intensity": 1.0}], dtype=object),
                "hsqc_nmr_peaks": np.array([{"1H_centroid": 1.2, "13C_centroid": 30.0}], dtype=object),
            },
        ]
    ).to_parquet(raw / "aligned_chunk_0.parquet")

    commands = [
        ["01_prepare_msd_registry.py", "--input-root", str(raw), "--output", str(registry)],
        ["02_build_evidence_nodes.py", "--registry", str(registry), "--output", str(nodes)],
        ["03_build_hierarchical_index.py", "--nodes", str(nodes), "--output-dir", str(index), "--splits", "train", "val", "test"],
    ]
    for command in commands:
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / command[0]), *command[1:]],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    output = tmp_path / "hierarchical.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "05_export_spectrallm_prompts.py"),
            "--registry",
            str(registry),
            "--index-dir",
            str(index),
            "--split",
            "train",
            "--output",
            str(output),
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    text = output.read_text(encoding="utf-8")
    assert "##SMILES:" in text
    assert "[HIERARCHICAL EVIDENCE]" in text


def test_prepare_jsonl_registry_normalizes_spectrallm_inputs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    jsonl = tmp_path / "msd_trainval_raw.jsonl"
    raman_jsonl = tmp_path / "msd_trainval_raman.jsonl"
    registry = tmp_path / "registry.parquet"
    nodes = tmp_path / "nodes.parquet"
    record = {
        "sample_id": "multimodal_spectroscopic_dataset:0",
        "dataset": "multimodal_spectroscopic_dataset",
        "source": "aligned_chunk_0.parquet",
        "smiles": "COc1ccccc1",
        "spectra": [
            {"modality": "cnmr", "payload": {"C-shifts": "160.0,55.0", "Intensities": "1.0,0.5"}},
            {"modality": "hnmr", "payload": {"H-shifts": "7.2,3.8", "Intensities": "5.0,3.0"}},
            {
                "modality": "hsqc",
                "payload": {
                    "H-shifts": "7.2,3.8",
                    "C-shifts": "128.0,55.0",
                    "Intensities": "1.0,1.0",
                },
            },
            {"modality": "ms", "payload": {"mzs": "91.0,121.0", "intensities": "100,20"}},
            {"modality": "ir", "payload": {"Wavenumbers": [3050.0, 1600.0], "Intensities": [0.8, 1.0]}},
        ],
        "metadata": {"molecular_formula": "C7H8O", "collision_energy": "10eV", "ion_mode": "positive"},
    }
    jsonl.write_text(json.dumps(record) + "\n", encoding="utf-8")
    raman_record = {
        "sample_id": "multimodal_spectroscopic_dataset:0:raman",
        "dataset": "multimodal_spectroscopic_dataset",
        "smiles": "COc1ccccc1",
        "spectra": [{"modality": "raman", "payload": {"Wavenumbers": [1600.0], "Intensities": [1.0]}}],
        "metadata": {"molecular_formula": "C7H8O"},
    }
    raman_jsonl.write_text(json.dumps(raman_record) + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "07_prepare_jsonl_registry.py"),
            "--input",
            str(jsonl),
            "--input",
            str(raman_jsonl),
            "--output",
            str(registry),
            "--merge-by",
            "canonical_smiles",
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    frame = pd.read_parquet(registry)
    assert len(frame) == 1
    assert frame.loc[0, "split"] == "train"
    assert set(frame.loc[0, "available_modalities"].split(",")) == {"c_nmr", "h_nmr", "hsqc", "ir", "msms", "raman"}

    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "02_build_evidence_nodes.py"),
            "--registry",
            str(registry),
            "--output",
            str(nodes),
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    node_frame = pd.read_parquet(nodes)
    assert {"peak", "environment", "functional_hint", "candidate_molecule"} <= set(node_frame["kind"])
