from __future__ import annotations

from specrag import training
from specrag.data import spectra_prompt
from specrag.evidence import query_support
from specrag.retrieval import spectral
from specrag.workflows import raftcase, sdbs_evaluation, sdbs_evidence


def test_public_api_uses_paper_terminology():
    expected_symbols = {
        training: {
            "EVIDENCE_CONDITIONED_TARGET_STAGES",
            "validate_evidence_conditioned_record",
            "validate_evidence_conditioned_dataset",
        },
        spectra_prompt: {"available_modalities"},
        spectral: {
            "build_reference_database",
            "build_spectral_representation",
            "recall_reference_indices",
            "recall_reference_indices_excluding_query",
        },
        query_support: {
            "detect_ir_band_cues",
            "extract_ms_spectral_cues",
            "detect_query_spectral_support",
            "detect_ms_halogen_cue",
            "FUNCTIONAL_GROUP_SPECTRAL_GATES",
        },
        raftcase: {
            "SYSTEM_PROMPT",
            "COARSE_TO_FINE_INSTRUCTION",
            "render_hierarchical_evidence",
            "build_evidence_conditioned_target",
            "strip_answer_schema",
        },
        sdbs_evaluation: {"select_reranked_candidate"},
        sdbs_evidence: {
            "functional_group_consensus",
            "render_abstaining_evidence",
        },
    }
    for module, symbols in expected_symbols.items():
        for symbol in symbols:
            assert hasattr(module, symbol), f"{module.__name__}.{symbol} is missing"


def test_experimental_shorthand_is_not_part_of_the_public_api():
    deprecated_symbols = {
        training: {
            "RAFTCASE_STAGES",
            "validate_raftcase_record",
            "validate_raftcase_dataset",
        },
        spectra_prompt: {"present_modalities"},
        spectral: {
            "build_reference",
            "hist_of",
            "top_indices_excluding",
            "top_indices_masked",
        },
        query_support: {
            "ir_bands",
            "ms_hints",
            "ms_halogen",
            "spectral_support",
            "FG_GATE",
        },
        raftcase: {"SYS", "CASE_INSTR", "hints_block", "case_target", "spectra_body"},
        sdbs_evaluation: {"select_candidate"},
        sdbs_evidence: {"consensus_functional_groups", "fallback_hints_block"},
    }
    for module, symbols in deprecated_symbols.items():
        for symbol in symbols:
            assert not hasattr(module, symbol), f"deprecated name remains: {module.__name__}.{symbol}"
