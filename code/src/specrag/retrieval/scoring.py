"""Explainable scoring for hierarchical evidence retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from specrag.evidence.schema import EvidenceNode


DEFAULT_WEIGHTS = {
    "label": 1.0,
    "peak": 0.7,
    "relation": 1.2,
    "motif": 1.0,
    "candidate_support": 0.5,
    "mass": 0.3,
}


@dataclass
class ScoreBreakdown:
    score: float
    reasons: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return str(text).lower().strip()


def score_label_match(query_node: EvidenceNode, index_node: EvidenceNode) -> ScoreBreakdown:
    if _norm(query_node.label) == _norm(index_node.label):
        return ScoreBreakdown(1.0 * query_node.confidence * index_node.confidence, [f"label matched: {query_node.label}"])
    if _norm(query_node.label) in _norm(index_node.label) or _norm(index_node.label) in _norm(query_node.label):
        return ScoreBreakdown(0.5 * query_node.confidence * index_node.confidence, [f"partial label match: {query_node.label} ~ {index_node.label}"])
    return ScoreBreakdown(0.0, [])


def score_peak_match(query_peak: EvidenceNode, index_peak: EvidenceNode, tolerance: float | dict = 0.1) -> ScoreBreakdown:
    q_mod = query_peak.features.get("modality")
    i_mod = index_peak.features.get("modality")
    if q_mod != i_mod:
        return ScoreBreakdown(0.0, [])
    q_pos = query_peak.features.get("position")
    i_pos = index_peak.features.get("position")
    if q_pos is None or i_pos is None:
        return ScoreBreakdown(0.0, [])
    tol = tolerance.get(q_mod, 0.1) if isinstance(tolerance, dict) else tolerance
    delta = abs(float(q_pos) - float(i_pos))
    score = max(0.0, 1.0 - delta / max(float(tol), 1e-8))
    reasons = []
    if score > 0:
        reasons.append(f"{q_mod} peak matched within {delta:.4g}")
    if q_mod == "hsqc":
        q_pair = query_peak.features.get("paired_position")
        i_pair = index_peak.features.get("paired_position")
        if q_pair is None or i_pair is None:
            return ScoreBreakdown(score * 0.5, reasons)
        c_tol = tolerance.get("hsqc_c", 1.0) if isinstance(tolerance, dict) else max(float(tol), 1.0)
        c_delta = abs(float(q_pair) - float(i_pair))
        c_score = max(0.0, 1.0 - c_delta / max(float(c_tol), 1e-8))
        score = score * c_score
        if score > 0:
            reasons.append(f"HSQC C pair matched within {c_delta:.4g}")
    return ScoreBreakdown(score * query_peak.confidence * index_peak.confidence, reasons)


def score_relation_match(query_relation: EvidenceNode, index_relation: EvidenceNode) -> ScoreBreakdown:
    if query_relation.kind != "relation" or index_relation.kind != "relation":
        return score_label_match(query_relation, index_relation)
    if _norm(query_relation.label) != _norm(index_relation.label):
        label_score = score_label_match(query_relation, index_relation)
        if label_score.score <= 0:
            return label_score
        return ScoreBreakdown(min(1.0, label_score.score * 1.2), label_score.reasons + ["relation evidence matched"])
    score = 1.0
    reasons = [f"label matched: {query_relation.label}", "relation evidence matched"]
    if score <= 0:
        return label_score
    return ScoreBreakdown(score, reasons)


def score_node_pair(
    query_node: EvidenceNode,
    index_node: EvidenceNode,
    weights: dict[str, float] | None = None,
) -> ScoreBreakdown:
    weights = weights or DEFAULT_WEIGHTS
    if query_node.kind == "peak" and index_node.kind == "peak":
        base = score_peak_match(query_node, index_node, {"h_nmr": 0.08, "c_nmr": 1.0, "ir": 30.0, "msms": 0.5, "hsqc": 0.08, "hsqc_c": 1.0})
        return ScoreBreakdown(base.score * weights.get("peak", 1.0), base.reasons)
    if query_node.kind == "relation" or index_node.kind == "relation":
        base = score_relation_match(query_node, index_node)
        return ScoreBreakdown(base.score * weights.get("relation", 1.0), base.reasons)
    base = score_label_match(query_node, index_node)
    return ScoreBreakdown(base.score * weights.get("label", 1.0), base.reasons)
