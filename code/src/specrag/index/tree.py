"""Hierarchical evidence tree representation."""

from __future__ import annotations

from dataclasses import dataclass

from specrag.evidence.schema import EvidenceLevel, EvidenceNode


@dataclass
class EvidenceEdge:
    parent_id: str
    child_id: str
    relation_type: str
    weight: float = 1.0


class EvidenceTree:
    """Directed evidence hierarchy with parent -> child edges."""

    def __init__(self, nodes: dict[str, EvidenceNode], edges: list[EvidenceEdge]):
        self.nodes = nodes
        self.edges = edges
        self._children: dict[str, list[str]] = {}
        self._parents: dict[str, list[str]] = {}
        for edge in edges:
            self._children.setdefault(edge.parent_id, []).append(edge.child_id)
            self._parents.setdefault(edge.child_id, []).append(edge.parent_id)

    def children(self, node_id: str) -> list[str]:
        return list(self._children.get(node_id, []))

    def parents(self, node_id: str) -> list[str]:
        return list(self._parents.get(node_id, []))

    def layer(self, level: EvidenceLevel) -> list[EvidenceNode]:
        return [node for node in self.nodes.values() if node.level == level]

    def evidence_chains(self, start_node_id: str, max_depth: int = 4) -> list[list[EvidenceNode]]:
        """Return upward chains from a node to ancestors."""
        if start_node_id not in self.nodes:
            return []
        chains = []

        def walk(node_id: str, path: list[str]):
            if len(path) >= max_depth or not self.parents(node_id):
                chains.append([self.nodes[nid] for nid in path])
                return
            for parent_id in self.parents(node_id):
                walk(parent_id, path + [parent_id])

        walk(start_node_id, [start_node_id])
        return chains
