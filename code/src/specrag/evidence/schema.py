"""Typed evidence objects used across indexing, retrieval, and prompts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class EvidenceLevel(IntEnum):
    """Coarse hierarchy level for evidence nodes."""

    PEAK = 0
    RELATION = 1
    MOTIF = 2
    CANDIDATE = 3
    ABSTRACT = 4


@dataclass
class EvidenceNode:
    """A single interpretable assertion in the evidence hierarchy."""

    node_id: str
    level: EvidenceLevel
    kind: str
    label: str
    text: str
    confidence: float = 1.0
    source_peak_ids: list[str] = field(default_factory=list)
    source_mol_ids: list[int] = field(default_factory=list)
    parent_ids: list[str] = field(default_factory=list)
    children_ids: list[str] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def embedding_text(self) -> str:
        """Return deterministic text for lexical or dense indexing."""
        parts = [self.kind, self.label, self.text]
        modality = self.features.get("modality")
        if modality:
            parts.append(str(modality))
        return " ".join(str(part) for part in parts if part)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a pandas/JSON friendly mapping."""
        return {
            "node_id": self.node_id,
            "level": int(self.level),
            "kind": self.kind,
            "label": self.label,
            "text": self.text,
            "confidence": float(self.confidence),
            "source_peak_ids": list(self.source_peak_ids),
            "source_mol_ids": list(self.source_mol_ids),
            "parent_ids": list(self.parent_ids),
            "children_ids": list(self.children_ids),
            "features": dict(self.features),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvidenceNode":
        """Deserialize from a pandas/JSON friendly mapping."""
        return cls(
            node_id=str(payload["node_id"]),
            level=EvidenceLevel(int(payload["level"])),
            kind=str(payload["kind"]),
            label=str(payload["label"]),
            text=str(payload.get("text") or payload["label"]),
            confidence=float(payload.get("confidence", 1.0)),
            source_peak_ids=list(payload.get("source_peak_ids") or []),
            source_mol_ids=[int(x) for x in payload.get("source_mol_ids") or []],
            parent_ids=list(payload.get("parent_ids") or []),
            children_ids=list(payload.get("children_ids") or []),
            features=dict(payload.get("features") or {}),
            provenance=dict(payload.get("provenance") or {}),
        )
