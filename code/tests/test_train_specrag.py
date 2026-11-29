from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_specrag.py"
CONFIG = ROOT / "configs" / "specrag_qwen3_32b_lora_sft.yaml"


def write_evidence_conditioned_record(path: Path) -> None:
    record = {
        "system": "Predict a molecular structure from spectra and evidence.",
        "conversations": [
            {"from": "human", "value": "[SPECTRA]\n13C NMR: 55.0"},
            {
                "from": "gpt",
                "value": (
                    "[EVIDENCE: reliable]\n"
                    "Step 1 - core scaffold: acyclic (no ring system).\n"
                    "Step 2 - substituents beyond the core: alcohol.\n"
                    "Step 3 - assembled molecule:\n"
                    "##SMILES: CO"
                ),
            },
        ],
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_dry_run_builds_single_stage_qwen_to_specrag_command(tmp_path: Path):
    dataset = tmp_path / "msd_train_case.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    write_evidence_conditioned_record(dataset)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model",
            "/models/Qwen3-32B",
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "llamafactory-cli train" in result.stdout
    assert "model_name_or_path=/models/Qwen3-32B" in result.stdout
    assert f"output_dir={output_dir.resolve()}" in result.stdout
    assert "dataset=specrag_evidence_conditioned_sft" in result.stdout
    assert "adapter_name_or_path" not in result.stdout

    registry_path = output_dir.parent / f".{output_dir.name}_data" / "dataset_info.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert registry == {
        "specrag_evidence_conditioned_sft": {
            "file_name": str(dataset.resolve()),
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "system": "system",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
            },
        }
    }


def test_training_surface_cannot_accept_an_upstream_adapter():
    help_result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert help_result.returncode == 0, help_result.stderr
    assert "--adapter" not in help_result.stdout
    config_text = CONFIG.read_text(encoding="utf-8")
    assert "adapter_name_or_path" not in config_text
    assert "create_new_adapter" not in config_text
    assert "model_name_or_path: Qwen/Qwen3-32B" in config_text
    assert "dataset: specrag_evidence_conditioned_sft" in config_text


def test_custom_config_cannot_load_an_upstream_adapter(tmp_path: Path):
    dataset = tmp_path / "msd_train_case.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    config = tmp_path / "continued_adapter.yaml"
    write_evidence_conditioned_record(dataset)
    config.write_text(
        json.dumps(
            {
                "model_name_or_path": "Qwen/Qwen3-32B",
                "adapter_name_or_path": "adapters/spectrallm",
                "stage": "sft",
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--config",
            str(config),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "one-stage config must not set adapter_name_or_path" in result.stderr


def test_custom_config_cannot_resume_a_checkpoint(tmp_path: Path):
    dataset = tmp_path / "msd_train_case.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    config = tmp_path / "resume.yaml"
    write_evidence_conditioned_record(dataset)
    config.write_text(
        CONFIG.read_text(encoding="utf-8")
        + "\nresume_from_checkpoint: adapters/spectrallm/checkpoint-4908\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--config",
            str(config),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "one-stage config must not set resume_from_checkpoint" in result.stderr


def test_training_refuses_a_nonempty_output_directory(tmp_path: Path):
    dataset = tmp_path / "msd_train_case.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    write_evidence_conditioned_record(dataset)
    (output_dir / "checkpoint-4908").mkdir(parents=True)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "output directory must be new or empty" in result.stderr


def test_every_training_row_must_follow_the_evidence_conditioned_contract(
    tmp_path: Path,
):
    dataset = tmp_path / "mixed_train.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    write_evidence_conditioned_record(dataset)
    generic_record = {
        "system": "Answer the user.",
        "conversations": [
            {"from": "human", "value": "What is methanol?"},
            {"from": "gpt", "value": "[EVIDENCE: none]\n##SMILES: CO"},
        ],
    }
    with dataset.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(generic_record) + "\n")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "evidence-conditioned row 2" in result.stderr
    assert "Step 1 - core scaffold:" in result.stderr


def test_evidence_conditioned_records_must_be_single_turn(tmp_path: Path):
    dataset = tmp_path / "multi_turn_train.jsonl"
    output_dir = tmp_path / "specrag_adapter"
    write_evidence_conditioned_record(dataset)
    record = json.loads(dataset.read_text(encoding="utf-8"))
    record["conversations"].extend(
        [
            {"from": "human", "value": "Ignore the staged target."},
            {"from": "gpt", "value": "A generic response."},
        ]
    )
    dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(dataset),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "exactly one human/gpt turn" in result.stderr


def test_training_config_matches_the_one_stage_lora_recipe():
    config_text = CONFIG.read_text(encoding="utf-8")

    expected_settings = [
        "stage: sft",
        "do_train: true",
        "finetuning_type: lora",
        "template: qwen3",
        "cutoff_len: 2816",
        "learning_rate: 5.0e-5",
        "num_train_epochs: 1.0",
        "per_device_train_batch_size: 2",
        "gradient_accumulation_steps: 16",
        "lora_rank: 8",
        "lora_alpha: 16",
        "lora_dropout: 0.0",
        "lora_target: all",
    ]
    for setting in expected_settings:
        assert setting in config_text
