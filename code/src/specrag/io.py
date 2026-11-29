"""Shared serialization helpers for CLI scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from specrag.evidence.schema import EvidenceNode


def to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas-heavy payloads into JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def dumps_json(value: Any) -> str:
    return json.dumps(to_jsonable(value), ensure_ascii=False)


def loads_json(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return json.loads(value)
    return value


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def nodes_to_frame(nodes: list[EvidenceNode]) -> pd.DataFrame:
    rows = []
    for node in nodes:
        row = node.to_dict()
        for key in ("source_peak_ids", "source_mol_ids", "parent_ids", "children_ids", "features", "provenance"):
            row[key] = json.dumps(row[key])
        rows.append(row)
    return pd.DataFrame(rows)


def nodes_from_frame(frame: pd.DataFrame) -> list[EvidenceNode]:
    nodes = []
    for _, row in frame.iterrows():
        payload = row.to_dict()
        for key in ("source_peak_ids", "source_mol_ids", "parent_ids", "children_ids", "features", "provenance"):
            value = payload.get(key)
            if isinstance(value, str):
                payload[key] = json.loads(value)
        nodes.append(EvidenceNode.from_dict(payload))
    return nodes
