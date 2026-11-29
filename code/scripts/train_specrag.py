#!/usr/bin/env python3
"""Train the SpecRAG LoRA directly from a Qwen3-32B base model."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.training import (  # noqa: E402
    validate_dataset_name,
    validate_new_output_dir,
    validate_one_stage_config,
    validate_evidence_conditioned_dataset,
    write_dataset_registry,
)


DEFAULT_MODEL = "Qwen/Qwen3-32B"
DEFAULT_DATASET_NAME = "specrag_evidence_conditioned_sft"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "specrag_qwen3_32b_lora_sft.yaml"


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the evidence-conditioned SpecRAG LoRA in one parameter-update "
            "stage directly from Qwen3-32B."
        )
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Qwen3-32B base-model path or Hugging Face identifier.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help=(
            "Evidence-conditioned ShareGPT JSONL produced by "
            "build_raftcase_dataset.py."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination for the new SpecRAG LoRA adapter.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="LLaMA-Factory one-stage SFT YAML.",
    )
    parser.add_argument(
        "--dataset-name",
        default=DEFAULT_DATASET_NAME,
        help="Dataset key written to dataset_info.json.",
    )
    parser.add_argument(
        "--dataset-info-dir",
        type=Path,
        help="Registry directory; defaults to a hidden sibling of the output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, write dataset_info.json, and print the command without training.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def build_command(
    *,
    config: Path,
    model: str,
    dataset_dir: Path,
    dataset_name: str,
    output_dir: Path,
) -> list[str]:
    return [
        "llamafactory-cli",
        "train",
        str(config),
        f"model_name_or_path={model}",
        f"dataset_dir={dataset_dir}",
        f"dataset={dataset_name}",
        f"output_dir={output_dir}",
    ]


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    config = args.config.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(f"training config not found: {config}")

    validate_one_stage_config(config)
    validate_new_output_dir(output_dir)
    validate_dataset_name(args.dataset_name)
    validate_evidence_conditioned_dataset(dataset)

    dataset_info_dir = args.dataset_info_dir
    if dataset_info_dir is None:
        dataset_info_dir = output_dir.parent / f".{output_dir.name}_data"
    dataset_info_dir = dataset_info_dir.expanduser().resolve()
    write_dataset_registry(dataset, dataset_info_dir, args.dataset_name)

    command = build_command(
        config=config,
        model=args.model,
        dataset_dir=dataset_info_dir,
        dataset_name=args.dataset_name,
        output_dir=output_dir,
    )
    if args.dry_run:
        print(shlex.join(command))
        return 0

    if shutil.which(command[0]) is None:
        print(
            "llamafactory-cli was not found in PATH. Install LLaMA-Factory before training.",
            file=sys.stderr,
        )
        return 1

    completed = subprocess.run(command, cwd=config.parent.parent, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
