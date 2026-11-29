"""Top-down hierarchical evidence retrieval."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from collections import defaultdict

from specrag.evidence.generator import generate_query_evidence
from specrag.evidence.schema import EvidenceNode
from specrag.index.tree import EvidenceTree
from specrag.retrieval.scoring import score_node_pair


@dataclass
class EvidenceChain:
    nodes: list[EvidenceNode]
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    chains: list[EvidenceChain]
    motif_votes: dict[str, float]
    candidate_support: dict[str, float]
    conflicts: list[str]
    timing: dict[str, float]


def _descendants(tree: EvidenceTree, node_id: str, max_depth: int = 4) -> list[str]:
    result = []

    def walk(current: str, depth: int):
        if depth > max_depth:
            return
        for child in tree.children(current):
            result.append(child)
            walk(child, depth + 1)

    walk(node_id, 0)
    return result


def _chain_from_match(
    tree: EvidenceTree,
    node: EvidenceNode,
    score: float,
    reasons: list[str],
    excluded_mol_ids: set[int] | None = None,
) -> EvidenceChain:
    chains = tree.evidence_chains(node.node_id, max_depth=4)
    if chains:
        nodes = max(chains, key=len)
    else:
        nodes = [node]
    if excluded_mol_ids:
        nodes = [
            replace(
                item,
                source_mol_ids=[mol_id for mol_id in item.source_mol_ids if mol_id not in excluded_mol_ids],
            )
            for item in nodes
        ]
    return EvidenceChain(nodes=nodes, score=score, reasons=reasons)


def retrieve_evidence(
    query_spectra: dict,
    index: EvidenceTree,
    top_k: int = 8,
    max_chains: int = 5,
    exclude_mol_ids: list[int] | None = None,
    exclude_canonical_smiles: list[str] | None = None,
) -> RetrievalResult:
    """Retrieve ranked evidence chains for query spectra."""
    start = time.time()
    excluded = set(exclude_mol_ids or [])
    excluded_smiles = {str(smiles) for smiles in (exclude_canonical_smiles or []) if smiles}
    excluded_by_smiles = _mol_ids_for_smiles(index, excluded_smiles)
    excluded.update(excluded_by_smiles)
    query_nodes = generate_query_evidence(query_spectra)
    candidates = [
        node for node in index.nodes.values()
        if not excluded.intersection(set(node.source_mol_ids))
    ]
    scored: list[EvidenceChain] = []
    for query_node in query_nodes:
        if query_node.kind == "peak":
            # Peak nodes are useful for provenance but too broad as first-stage queries.
            continue
        for node in candidates:
            if node.kind == "candidate_molecule":
                continue
            breakdown = score_node_pair(query_node, node)
            if breakdown.score > 0:
                scored.append(_chain_from_match(index, node, breakdown.score, breakdown.reasons, excluded))
    scored.sort(key=lambda chain: chain.score, reverse=True)
    chains = scored[:max_chains]

    motif_votes: dict[str, float] = defaultdict(float)
    candidate_support: dict[str, float] = defaultdict(float)
    for chain in scored[:top_k]:
        for node in chain.nodes:
            if node.kind in {"relation", "environment", "functional_hint", "ms_fragment", "rdkit_functional_group", "brics_fragment"}:
                motif_votes[node.label] += chain.score
            for mol_id in node.source_mol_ids:
                if mol_id not in excluded:
                    candidate_support[str(mol_id)] += chain.score

    conflicts = []
    if motif_votes.get("carbonyl", 0) > 0 and not any("carbonyl" in label for label in motif_votes):
        conflicts.append("carbonyl hint lacked supporting retrieved evidence")

    return RetrievalResult(
        chains=chains,
        motif_votes=dict(sorted(motif_votes.items(), key=lambda x: x[1], reverse=True)),
        candidate_support=dict(sorted(candidate_support.items(), key=lambda x: x[1], reverse=True)),
        conflicts=conflicts,
        timing={"total": time.time() - start},
    )


def _mol_ids_for_smiles(index: EvidenceTree, canonical_smiles: set[str]) -> set[int]:
    if not canonical_smiles:
        return set()
    excluded = set()
    for node in index.nodes.values():
        node_smiles = node.features.get("canonical_smiles")
        if node_smiles in canonical_smiles:
            excluded.update(int(mol_id) for mol_id in node.source_mol_ids)
    return excluded
