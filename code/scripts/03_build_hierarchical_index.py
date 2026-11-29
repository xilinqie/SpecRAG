"""Build and persist a deterministic hierarchical evidence index."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.index.builder import build_evidence_tree
from specrag.index.store import save_tree
from specrag.io import nodes_from_frame


def _parquet_parts(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.parquet"))
    return [path]


def _load_nodes(path: Path, exclude_kinds: set[str]) -> list:
    nodes = []
    start = time.time()
    parts = _parquet_parts(path)
    for index, part in enumerate(parts, start=1):
        frame = pd.read_parquet(part)
        if exclude_kinds:
            frame = frame[~frame["kind"].astype(str).isin(exclude_kinds)]
        nodes.extend(nodes_from_frame(frame))
        elapsed = max(time.time() - start, 1e-6)
        print(
            f"loaded part {index}/{len(parts)}; kept_rows={len(frame)}; total_nodes={len(nodes)}; rate={len(nodes)/elapsed:.1f} nodes/s",
            flush=True,
        )
    return nodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="*", default=["train"], help="Registry splits to include in the retrieval index.")
    parser.add_argument("--collapse-small-families", action="store_true")
    parser.add_argument("--exclude-kinds", nargs="*", default=[], help="Evidence node kinds to omit, e.g. peak.")
    parser.add_argument("--save-part-size", type=int, default=0, help="Rows per parquet part for index nodes/edges. Default 0 writes single files.")
    parser.add_argument("--no-link-peaks", action="store_true", help="Skip supported_by_peak edges when raw peak nodes are excluded.")
    parser.add_argument(
        "--no-populate-node-links",
        action="store_true",
        help="Skip writing parent_ids/children_ids into node payloads. EvidenceTree still reconstructs links from edges.",
    )
    args = parser.parse_args()

    start = time.time()
    nodes = _load_nodes(Path(args.nodes), set(args.exclude_kinds))
    if args.splits:
        allowed = set(args.splits)
        nodes = [
            node for node in nodes
            if node.features.get("split") in allowed or node.features.get("split") is None
        ]
        print(f"after split filter: {len(nodes)} nodes", flush=True)
    print("building evidence tree", flush=True)
    tree = build_evidence_tree(
        nodes,
        collapse_small_families=args.collapse_small_families,
        link_peaks=not args.no_link_peaks,
        populate_node_links=not args.no_populate_node_links,
    )
    print(f"saving tree with {len(tree.nodes)} nodes and {len(tree.edges)} edges", flush=True)
    save_tree(tree, args.output_dir, part_size=args.save_part_size)
    print(f"completed in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
