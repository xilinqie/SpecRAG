"""Build deterministic chemistry-aware evidence hierarchies."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from specrag.evidence.schema import EvidenceLevel, EvidenceNode
from specrag.index.tree import EvidenceEdge, EvidenceTree


def _family_label(node: EvidenceNode) -> str:
    label = node.label
    if "carbonyl" in label:
        return "functional_family:carbonyl"
    if "aromatic" in label or label == "arene":
        return "functional_family:aromatic"
    if "alkyl" in label:
        return "nmr_family:alkyl"
    if node.kind in {"brics_fragment", "ms_fragment"}:
        return f"fragment_family:{label}"
    if node.kind == "scaffold":
        digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:10]
        return f"scaffold_family:{digest}"
    if node.kind == "candidate_molecule":
        return "candidate_family:indexed_molecule"
    return f"{node.kind}_family:{label}"


def _abstract_node(label: str, source_mol_ids: list[int]) -> EvidenceNode:
    return EvidenceNode(
        node_id="abs:" + hashlib.sha1(label.encode("utf-8")).hexdigest()[:16],
        level=EvidenceLevel.ABSTRACT,
        kind="abstract",
        label=label,
        text=f"Hierarchical abstract evidence node: {label}",
        confidence=1.0,
        source_mol_ids=sorted(set(source_mol_ids)),
    )


def build_evidence_tree(
    evidence_nodes: list[EvidenceNode],
    collapse_small_families: bool = False,
    min_children: int = 2,
    link_peaks: bool = True,
    populate_node_links: bool = True,
) -> EvidenceTree:
    """Build a deterministic evidence hierarchy from evidence nodes."""
    nodes = {node.node_id: node for node in evidence_nodes}
    edges: list[EvidenceEdge] = []

    # Link spectral motif/relation nodes to raw peak nodes when peak nodes are present.
    # Large compact indexes often omit raw peaks, so this pass can be skipped.
    if link_peaks:
        by_peak: dict[str, list[EvidenceNode]] = defaultdict(list)
        for node in evidence_nodes:
            if node.kind != "peak":
                for peak_id in node.source_peak_ids:
                    by_peak[peak_id].append(node)
        for peak_id, parents in by_peak.items():
            if peak_id in nodes:
                for parent in parents:
                    edges.append(EvidenceEdge(parent.node_id, peak_id, "supported_by_peak", parent.confidence))

    # Link all non-abstract, non-peak nodes to deterministic abstract family nodes.
    family_members: dict[str, list[EvidenceNode]] = defaultdict(list)
    for node in evidence_nodes:
        if node.level != EvidenceLevel.PEAK and node.kind != "abstract":
            family_members[_family_label(node)].append(node)

    for label, members in family_members.items():
        if collapse_small_families and len(members) < min_children:
            label = f"misc_family:{members[0].kind}"
        abstract = nodes.get("abs:" + hashlib.sha1(label.encode("utf-8")).hexdigest()[:16])
        if abstract is None:
            abstract = _abstract_node(label, [mid for member in members for mid in member.source_mol_ids])
            nodes[abstract.node_id] = abstract
        for member in members:
            edges.append(EvidenceEdge(abstract.node_id, member.node_id, "abstracts", member.confidence))

    if populate_node_links:
        for edge in edges:
            if edge.parent_id in nodes and edge.child_id in nodes:
                parent = nodes[edge.parent_id]
                child = nodes[edge.child_id]
                if edge.child_id not in parent.children_ids:
                    parent.children_ids.append(edge.child_id)
                if edge.parent_id not in child.parent_ids:
                    child.parent_ids.append(edge.parent_id)

    return EvidenceTree(nodes, edges)
