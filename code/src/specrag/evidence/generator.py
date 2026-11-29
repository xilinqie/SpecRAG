"""Generate structured peak-structure evidence nodes."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

from specrag.chem.annotations import (
    extract_brics_fragments,
    extract_murcko_scaffold,
    match_functional_groups,
    molecular_weight,
)
from specrag.chem.ranges import classify_c_shift, classify_h_shift, classify_hsqc_pair, classify_ir_peak
from specrag.data.msd import MoleculeRecord
from specrag.data.peaks import (
    PeakObservation,
    extract_ir_peaks,
    normalize_c_nmr_peaks,
    normalize_h_nmr_peaks,
    normalize_hsqc_peaks,
    normalize_msms_peaks,
)
from specrag.evidence.schema import EvidenceLevel, EvidenceNode


def _stable_id(*parts: Any) -> str:
    text = "|".join(str(part) for part in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _text_for_peak(peak: PeakObservation) -> str:
    if peak.modality == "hsqc":
        return f"HSQC peak (H {peak.position:.2f} ppm, C {peak.paired_position:.2f} ppm)"
    if peak.modality == "msms":
        return f"MS/MS peak m/z {peak.position:.4g}, intensity {peak.intensity}"
    if peak.modality == "ir":
        return f"IR peak {peak.position:.1f} cm-1"
    return f"{peak.modality} peak {peak.position:.2f}"


def _peak_node(peak: PeakObservation, mol_id: int | None, ordinal: int, split: str | None = None) -> EvidenceNode:
    node_id = _stable_id("peak", mol_id, ordinal, peak.modality, peak.position, peak.paired_position, peak.fragment)
    return EvidenceNode(
        node_id=node_id,
        level=EvidenceLevel.PEAK,
        kind="peak",
        label=_text_for_peak(peak),
        text=_text_for_peak(peak),
        confidence=1.0,
        source_peak_ids=[node_id],
        source_mol_ids=[] if mol_id is None else [mol_id],
        features={
            "modality": peak.modality,
            "position": peak.position,
            "paired_position": peak.paired_position,
            "intensity": peak.intensity,
            "width": peak.width,
            "fragment": peak.fragment,
            "energy": peak.energy,
            "split": split,
        },
        provenance={"source_column": peak.source_column, **peak.metadata},
    )


def _normalise_spectra_peaks(spectra: dict[str, dict], row_index: int | None = None) -> list[PeakObservation]:
    peaks: list[PeakObservation] = []
    if "h_nmr" in spectra:
        peaks.extend(normalize_h_nmr_peaks(spectra["h_nmr"].get("peaks"), row_index=row_index))
    if "c_nmr" in spectra:
        peaks.extend(normalize_c_nmr_peaks(spectra["c_nmr"].get("peaks"), row_index=row_index))
    if "hsqc" in spectra:
        peaks.extend(normalize_hsqc_peaks(spectra["hsqc"].get("peaks"), row_index=row_index))
    if "ir" in spectra:
        ir = spectra["ir"]
        if "peaks" in ir:
            for item in ir.get("peaks") or []:
                peaks.append(PeakObservation("ir", float(item["position"]), intensity=float(item.get("intensity", 1.0)), source_column="ir_peaks"))
        else:
            peaks.extend(extract_ir_peaks(ir.get("intensity"), row_index=row_index))
    for key, payload in spectra.items():
        if key.startswith("msms"):
            peaks.extend(
                normalize_msms_peaks(
                    payload.get("peaks"),
                    fragments=payload.get("fragments"),
                    energy=payload.get("energy"),
                    polarity=payload.get("polarity"),
                    row_index=row_index,
                )
            )
    return peaks


def _motif_node(label: str, kind: str, peak_ids: list[str], mol_id: int | None, confidence: float, features: dict | None = None) -> EvidenceNode:
    return EvidenceNode(
        node_id=_stable_id(kind, label, mol_id, ",".join(sorted(peak_ids))),
        level=EvidenceLevel.RELATION if kind == "relation" else EvidenceLevel.MOTIF,
        kind=kind,
        label=label,
        text=f"{kind.replace('_', ' ')} evidence: {label}",
        confidence=confidence,
        source_peak_ids=peak_ids,
        source_mol_ids=[] if mol_id is None else [mol_id],
        features=features or {},
    )


def _generate_spectral_nodes(spectra: dict[str, dict], mol_id: int | None, row_index: int | None, split: str | None = None) -> list[EvidenceNode]:
    nodes = []
    peak_nodes = []
    for ordinal, peak in enumerate(_normalise_spectra_peaks(spectra, row_index=row_index)):
        node = _peak_node(peak, mol_id, ordinal, split=split)
        nodes.append(node)
        peak_nodes.append(node)

        labels = []
        if peak.modality == "h_nmr":
            labels = classify_h_shift(peak.position)
            kind = "environment"
            confidence = 0.55
        elif peak.modality == "c_nmr":
            labels = classify_c_shift(peak.position)
            kind = "environment"
            confidence = 0.55
        elif peak.modality == "ir":
            labels = classify_ir_peak(peak.position)
            kind = "functional_hint"
            confidence = 0.65
        elif peak.modality == "msms" and peak.fragment:
            labels = [str(peak.fragment)]
            kind = "ms_fragment"
            confidence = 0.8
        else:
            kind = "motif"
            confidence = 0.4
        for label in labels:
            nodes.append(_motif_node(label, kind, [node.node_id], mol_id, confidence, features=node.features))

    for peak in peak_nodes:
        if peak.features.get("modality") != "hsqc":
            continue
        relation_labels = classify_hsqc_pair(peak.features.get("position"), peak.features.get("paired_position"))
        for label in relation_labels:
            nodes.append(_motif_node(label, "relation", peak.source_peak_ids, mol_id, 0.8, features=peak.features))
    return _dedupe_nodes(nodes)


def _structure_nodes(record: MoleculeRecord) -> list[EvidenceNode]:
    nodes = []
    fg = match_functional_groups(record.canonical_smiles)
    for name, present in fg.items():
        if present:
            nodes.append(
                EvidenceNode(
                    node_id=_stable_id("fg", record.mol_id, name),
                    level=EvidenceLevel.MOTIF,
                    kind="rdkit_functional_group",
                    label=name,
                    text=f"RDKit structural functional group: {name}",
                    confidence=1.0,
                    source_mol_ids=[record.mol_id],
                    features={"split": record.split},
                )
            )
    for frag in extract_brics_fragments(record.canonical_smiles):
        nodes.append(
            EvidenceNode(
                node_id=_stable_id("brics", record.mol_id, frag),
                level=EvidenceLevel.MOTIF,
                kind="brics_fragment",
                label=frag,
                text=f"BRICS fragment evidence: {frag}",
                confidence=1.0,
                source_mol_ids=[record.mol_id],
                features={"split": record.split},
            )
        )
    scaffold = extract_murcko_scaffold(record.canonical_smiles)
    if scaffold:
        nodes.append(
            EvidenceNode(
                node_id=_stable_id("scaffold", record.mol_id, scaffold),
                level=EvidenceLevel.CANDIDATE,
                kind="scaffold",
                label=scaffold,
                text=f"Scaffold family evidence: {scaffold}",
                confidence=1.0,
                source_mol_ids=[record.mol_id],
                features={"split": record.split},
            )
        )
    mw = molecular_weight(record.canonical_smiles)
    features = {"canonical_smiles": record.canonical_smiles, "molecular_weight": mw, "split": record.split}
    nodes.append(
        EvidenceNode(
            node_id=_stable_id("candidate", record.mol_id, record.canonical_smiles),
            level=EvidenceLevel.CANDIDATE,
            kind="candidate_molecule",
            label=f"candidate:{record.mol_id}",
            text=f"Indexed candidate molecule {record.mol_id}",
            confidence=1.0,
            source_mol_ids=[record.mol_id],
            features=features,
        )
    )
    return nodes


def _dedupe_nodes(nodes: list[EvidenceNode]) -> list[EvidenceNode]:
    merged: dict[str, EvidenceNode] = {}
    for node in nodes:
        existing = merged.get(node.node_id)
        if existing is None:
            merged[node.node_id] = node
            continue
        existing.source_peak_ids = sorted(set(existing.source_peak_ids) | set(node.source_peak_ids))
        existing.source_mol_ids = sorted(set(existing.source_mol_ids) | set(node.source_mol_ids))
        existing.confidence = max(existing.confidence, node.confidence)
    return list(merged.values())


def generate_evidence_nodes(record: MoleculeRecord) -> list[EvidenceNode]:
    """Generate query-available spectral evidence plus index-only structure nodes."""
    return _dedupe_nodes(_generate_spectral_nodes(record.spectra, record.mol_id, record.row_index, record.split) + _structure_nodes(record))


def generate_query_evidence(query_spectra: dict) -> list[EvidenceNode]:
    """Generate query evidence without using target structure labels."""
    return _generate_spectral_nodes(query_spectra, mol_id=None, row_index=None)
