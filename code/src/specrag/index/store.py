"""Persistence and lexical indexing for evidence trees."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd

from specrag.evidence.schema import EvidenceNode
from specrag.index.tree import EvidenceEdge, EvidenceTree


def _node_row(node: EvidenceNode) -> dict:
    row = node.to_dict()
    for key in ("source_peak_ids", "source_mol_ids", "parent_ids", "children_ids", "features", "provenance"):
        row[key] = json.dumps(row[key])
    return row


def _prepare_output_path(path: Path, partitioned: bool) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if partitioned:
        path.mkdir(parents=True, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)


def _write_rows(rows: Iterable[dict], output_path: Path, part_size: int = 0) -> int:
    if part_size <= 0:
        frame = pd.DataFrame(list(rows))
        frame.to_parquet(output_path)
        return 1

    _prepare_output_path(output_path, partitioned=True)
    buffer = []
    part_index = 0
    for row in rows:
        buffer.append(row)
        if len(buffer) >= part_size:
            pd.DataFrame(buffer).to_parquet(output_path / f"part-{part_index:05d}.parquet")
            part_index += 1
            buffer = []
    if buffer:
        pd.DataFrame(buffer).to_parquet(output_path / f"part-{part_index:05d}.parquet")
        part_index += 1
    return part_index


def save_tree(tree: EvidenceTree, output_dir: str | Path, part_size: int = 0) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if part_size > 0:
        node_parts = _write_rows((_node_row(node) for node in tree.nodes.values()), output_dir / "nodes.parquet", part_size=part_size)
        edge_parts = _write_rows((edge.__dict__ for edge in tree.edges), output_dir / "edges.parquet", part_size=part_size)
    else:
        _prepare_output_path(output_dir / "nodes.parquet", partitioned=False)
        _prepare_output_path(output_dir / "edges.parquet", partitioned=False)
        node_parts = _write_rows((_node_row(node) for node in tree.nodes.values()), output_dir / "nodes.parquet", part_size=0)
        edge_parts = _write_rows((edge.__dict__ for edge in tree.edges), output_dir / "edges.parquet", part_size=0)
    (output_dir / "index_meta.json").write_text(
        json.dumps({"n_nodes": len(tree.nodes), "n_edges": len(tree.edges), "node_parts": node_parts, "edge_parts": edge_parts}, indent=2),
        encoding="utf-8",
    )


def load_tree(index_dir: str | Path) -> EvidenceTree:
    index_dir = Path(index_dir)
    nodes_df = pd.read_parquet(index_dir / "nodes.parquet")
    edges_df = pd.read_parquet(index_dir / "edges.parquet")
    node_payloads = []
    for _, row in nodes_df.iterrows():
        payload = row.to_dict()
        for key in ("source_peak_ids", "source_mol_ids", "parent_ids", "children_ids", "features", "provenance"):
            value = payload.get(key)
            if isinstance(value, str):
                payload[key] = json.loads(value)
        node_payloads.append(payload)
    nodes = {node.node_id: node for node in (EvidenceNode.from_dict(payload) for payload in node_payloads)}
    edges = [EvidenceEdge(**row.to_dict()) for _, row in edges_df.iterrows()]
    return EvidenceTree(nodes, edges)


def _tokens(text: str) -> set[str]:
    return {token for token in re.split(r"[^A-Za-z0-9_.:+-]+", text.lower()) if token}


def build_lexical_index(tree: EvidenceTree) -> dict[str, set[str]]:
    """Build a simple inverted index over labels, kinds, modalities, and rounded positions."""
    index: dict[str, set[str]] = {}
    for node in tree.nodes.values():
        toks = _tokens(f"{node.kind} {node.label} {node.text}")
        modality = node.features.get("modality")
        if modality:
            toks.add(str(modality).lower())
        pos = node.features.get("position")
        if modality and isinstance(pos, (int, float)):
            prefix = {"h_nmr": "h", "c_nmr": "c", "ir": "ir", "msms": "mz", "hsqc": "h"}.get(str(modality), str(modality))
            toks.add(f"{prefix}:{round(float(pos), 1)}")
        for token in toks:
            index.setdefault(token, set()).add(node.node_id)
    return index
