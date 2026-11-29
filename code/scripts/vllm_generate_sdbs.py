#!/usr/bin/env python3
"""One-GPU vLLM inference for reproducible SDBS sim-to-real runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--profile", choices=("single", "candidate"), required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--cutoff", type=int, default=2000)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.k is None:
        args.k = 1 if args.profile == "single" else 20
    return args


def main() -> None:
    args = parse_args()
    if args.profile == "single" and args.k != 1:
        raise ValueError("the single-output SpectraLLM profile requires K=1")
    if args.profile == "candidate" and args.k != 20:
        raise ValueError("the main SpecRAG candidate profile requires K=20")
    for path in (args.input, args.base, args.adapter):
        if not path.exists():
            raise FileNotFoundError(path)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    tokenizer_path = args.tokenizer or args.adapter
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

    def build_ids(record: dict) -> list[int]:
        messages = [
            {"role": "system", "content": record.get("system", "")},
            {"role": "user", "content": record.get("prompt", "")},
        ]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if len(ids) <= args.cutoff:
            return ids
        no_generation = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True)
        suffix_length = max(0, len(ids) - len(no_generation))
        return ids[: args.cutoff - suffix_length] + ids[len(ids) - suffix_length :]

    prompt_ids = [build_ids(record) for record in records]
    if not prompt_ids:
        raise ValueError("empty input")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "generated_predictions.jsonl"
    if output_path.exists():
        output_path.unlink()

    model = LLM(
        model=str(args.base),
        enable_lora=True,
        max_lora_rank=16,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=args.cutoff + args.max_new_tokens,
        trust_remote_code=True,
    )
    if args.profile == "single":
        sampling = SamplingParams(
            n=1,
            temperature=0.4,
            top_p=0.7,
            top_k=-1,
            max_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    else:
        sampling = SamplingParams(
            n=args.k,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    lora = LoRARequest("sdbs-adapter", 1, str(args.adapter))

    started = time.time()
    outputs = model.generate(
        [{"prompt_token_ids": ids} for ids in prompt_ids],
        sampling,
        lora_request=lora,
        use_tqdm=False,
    )
    with output_path.open("w", encoding="utf-8") as handle:
        for record, ids, output in zip(records, prompt_ids, outputs):
            for completion_index, completion in enumerate(output.outputs):
                row = {
                    "sample_id": record.get("sample_id"),
                    "source_line": record.get("source_line"),
                    "completion_index": completion_index,
                    "prompt": tokenizer.decode(ids),
                    "predict": completion.text,
                    "label": record.get("response", ""),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.time() - started
    expected = len(records) * args.k
    actual = sum(1 for _ in output_path.open(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError(f"generated row count mismatch: {actual} != {expected}")
    manifest = {
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "samples": len(records),
        "k": args.k,
        "profile": args.profile,
        "seed": args.seed,
        "base": str(args.base),
        "adapter": str(args.adapter),
        "tokenizer": str(tokenizer_path),
        "cutoff": args.cutoff,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_seconds": elapsed,
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
