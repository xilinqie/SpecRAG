"""Reusable contracts for one-stage SpecRAG adapter training."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml


FORBIDDEN_CONFIG_KEYS = (
    "adapter_name_or_path",
    "create_new_adapter",
    "resume_from_checkpoint",
)
REQUIRED_CONFIG_VALUES = {
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "lora",
    "template": "qwen3",
}
EVIDENCE_CONDITIONED_TARGET_STAGES = (
    "Step 1 - core scaffold:",
    "Step 2 - substituents beyond the core:",
    "Step 3 - assembled molecule:",
    "##SMILES:",
)


def validate_dataset_name(name: str) -> None:
    if re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None:
        raise ValueError("dataset name may contain only letters, digits, '.', '_', and '-'")


def validate_one_stage_config(path: Path) -> None:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"training config is not valid YAML: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"training config must be a YAML mapping: {path}")

    for key in FORBIDDEN_CONFIG_KEYS:
        if key in payload:
            raise ValueError(f"one-stage config must not set {key}: {path}")
    for key, expected in REQUIRED_CONFIG_VALUES.items():
        if payload.get(key) != expected:
            raise ValueError(f"one-stage config must set {key} to {expected!r}: {path}")


def validate_new_output_dir(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir() or any(path.iterdir()):
        raise ValueError(f"output directory must be new or empty: {path}")


def validate_evidence_conditioned_record(record: dict[str, object]) -> None:
    conversations = record.get("conversations")
    if not isinstance(record.get("system"), str):
        raise ValueError("record must contain a string 'system' field")
    if not isinstance(conversations, list) or len(conversations) != 2:
        raise ValueError("record must contain exactly one human/gpt turn")

    expected_roles = ("human", "gpt")
    for message, expected_role in zip(conversations, expected_roles):
        if not isinstance(message, dict):
            raise ValueError("conversation messages must be JSON objects")
        if message.get("from") != expected_role or not isinstance(message.get("value"), str):
            raise ValueError("conversation must contain string-valued human then gpt messages")

    assistant_text = conversations[1]["value"]
    evidence_states = ("[EVIDENCE: reliable]", "[EVIDENCE: unreliable]", "[EVIDENCE: none]")
    if not assistant_text.startswith(evidence_states):
        raise ValueError("assistant response must begin with a valid [EVIDENCE: ...] state")

    cursor = 0
    for marker in EVIDENCE_CONDITIONED_TARGET_STAGES:
        position = assistant_text.find(marker, cursor)
        if position < 0:
            raise ValueError(f"assistant response must contain '{marker}' in stage order")
        cursor = position + len(marker)


def validate_evidence_conditioned_dataset(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"evidence-conditioned dataset not found: {path}")

    record_count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record_count += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"evidence-conditioned row {line_number} is not valid JSON"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"evidence-conditioned row {line_number} must be a JSON object"
                )
            try:
                validate_evidence_conditioned_record(record)
            except ValueError as exc:
                raise ValueError(
                    f"evidence-conditioned row {line_number}: {exc}"
                ) from exc

    if record_count == 0:
        raise ValueError(f"evidence-conditioned dataset is empty: {path}")


def write_dataset_registry(dataset: Path, directory: Path, dataset_name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    registry = {
        dataset_name: {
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
    path = directory / "dataset_info.json"
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return path
