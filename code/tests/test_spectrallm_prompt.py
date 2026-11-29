from specrag.evidence.renderer import render_hierarchical_evidence
from specrag.prompt.spectrallm import build_spectrallm_prompt, render_spectra_text
from specrag.retrieval.retriever import EvidenceChain, RetrievalResult
from specrag.evidence.schema import EvidenceLevel, EvidenceNode


def _node(label, kind="motif"):
    return EvidenceNode(
        node_id=label,
        level=EvidenceLevel.MOTIF,
        kind=kind,
        label=label,
        text=label,
        confidence=0.8,
        source_peak_ids=["p1"],
    )


def test_render_hierarchical_evidence_hides_candidate_smiles_by_default():
    result = RetrievalResult(
        chains=[EvidenceChain(nodes=[_node("HSQC peak H 7.21 C 128.4", "peak"), _node("aromatic_ch_relation")], score=1.0, reasons=["match"])],
        motif_votes={"aromatic_ch_relation": 1.0},
        candidate_support={"c1ccccc1": 0.9},
        conflicts=[],
        timing={},
    )

    text = render_hierarchical_evidence(result)

    assert "[HIERARCHICAL EVIDENCE]" in text
    assert "Evidence chains:" in text
    assert "c1ccccc1" not in text


def test_build_spectrallm_prompt_preserves_answer_schema():
    spectra = {"h_nmr": {"peaks": [{"centroid": 7.2, "nH": 1}]}}
    prompt = build_spectrallm_prompt(
        spectra,
        evidence_text="[HIERARCHICAL EVIDENCE]\n[/HIERARCHICAL EVIDENCE]",
    )

    assert "##SMILES:" in prompt
    assert "[HIERARCHICAL EVIDENCE]" in prompt


def test_render_spectra_text_matches_spectrallm_style():
    text = render_spectra_text({"c_nmr": {"peaks": [{"delta (ppm)": 128.0, "intensity": 1.0}]}})

    assert "Carbon-13 Nuclear Magnetic Resonance" in text
    assert "C-shifts" in text
