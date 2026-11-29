"""Render retrieved evidence for LLM prompt injection."""

from __future__ import annotations

from specrag.retrieval.retriever import RetrievalResult


def render_hierarchical_evidence(
    result: RetrievalResult,
    max_chains: int = 5,
    include_candidate_smiles: bool = False,
) -> str:
    """Render a SpectraLLM-safe evidence block."""
    lines = ["[HIERARCHICAL EVIDENCE]", "High-level evidence:"]
    if result.motif_votes:
        for label, score in list(result.motif_votes.items())[:8]:
            lines.append(f"- {label} (support {score:.2f})")
    else:
        lines.append("- No confident hierarchical evidence retrieved.")

    lines.append("Evidence chains:")
    for chain in result.chains[:max_chains]:
        chain_text = " -> ".join(node.label for node in chain.nodes)
        peak_ids = sorted({pid for node in chain.nodes for pid in node.source_peak_ids})
        provenance = f" [peaks: {', '.join(peak_ids[:3])}]" if peak_ids else ""
        lines.append(f"- {chain_text} (score {chain.score:.2f}){provenance}")

    if include_candidate_smiles and result.candidate_support:
        lines.append("Candidate support:")
        for candidate, score in list(result.candidate_support.items())[:5]:
            lines.append(f"- {candidate}: {score:.2f}")

    lines.append("Conflicts or uncertainty:")
    if result.conflicts:
        for conflict in result.conflicts:
            lines.append(f"- {conflict}")
    else:
        lines.append("- No hard conflicts detected by deterministic evidence rules.")
    lines.append("[/HIERARCHICAL EVIDENCE]")
    return "\n".join(lines)
