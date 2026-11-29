"""SpectraLLM-compatible structure metrics for one predicted vs reference SMILES.

Replicates the metric suite in SpectraLLM's ``evaluate_structure_metrics.py`` so rerank
results are directly comparable to SpectraLLM's tables:

- ``validity``            valid-SMILES rate (pred parses)
- ``exact_match``         canonical exact match (top-1 accuracy)
- ``tanimoto``            ECFP4 (Morgan r=2, 2048-bit) Tanimoto
- ``cosine``              Morgan fingerprint cosine similarity
- ``maccs_tanimoto``      MACCS-keys Tanimoto
- ``functional_group``    Jaccard over a 17-group functional-group SMARTS set
- ``fraggle``             Fraggle similarity (1.0 if exact)
- ``mces``                Maximum Common Edge Subgraph DISTANCE (lower is better)
- ``mces_similarity``     common_bonds / max_bonds (higher is better)
- ``approx_match_rate``   1 if Tanimoto >= 0.675
- ``acceptable_match_rate`` 1 if Tanimoto >= 0.4

RDKit-optional: returns zeros if rdkit is unavailable.
"""

from __future__ import annotations

import math

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys, rdFMCS
    from rdkit.Chem.Fraggle import FraggleSim

    RDLogger.DisableLog("rdApp.*")
    _RDKIT = True
except Exception:  # pragma: no cover - environments without rdkit
    _RDKIT = False


FUNCTIONAL_GROUP_SMARTS: dict[str, str] = {
    "alkane": "[CX4]",
    "alkene": "[CX3]=[CX3]",
    "alkyne": "[CX2]#C",
    "arene": "[$([cX3](:*):*),$([cX2+](:*):*)]",
    "alcohol": "[#6][OX2H]",
    "ether": "[OD2]([#6])[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "haloalkane": "[#6][F,Cl,Br,I]",
    "acyl_halide": "[CX3](=[OX1])[F,Cl,Br,I]",
    "amine": "[NX3;!$(NC=O)]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "nitrile": "[NX1]#[CX2]",
    "sulfide": "[#16X2H0]",
    "thiol": "[#16X2H]",
}
_FG_MOLS = (
    {name: Chem.MolFromSmarts(smarts) for name, smarts in FUNCTIONAL_GROUP_SMARTS.items()}
    if _RDKIT
    else {}
)

METRIC_KEYS = [
    "validity",
    "exact_match",
    "tanimoto",
    "cosine",
    "maccs_tanimoto",
    "functional_group",
    "fraggle",
    "mces",
    "mces_similarity",
    "approx_match_rate",
    "acceptable_match_rate",
]
# how to aggregate for an "oracle" upper bound: max for everything except mces (a distance)
HIGHER_BETTER = {k: (k != "mces") for k in METRIC_KEYS}


def _mol(smiles: str):
    if not _RDKIT or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def _canonical(mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""


def _fg_set(mol) -> set:
    groups = set()
    if mol is None:
        return groups
    for name, pattern in _FG_MOLS.items():
        if pattern is not None and mol.HasSubstructMatch(pattern):
            groups.add(name)
    return groups


def _jaccard(left: set, right: set) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return (len(left & right) / len(union)) if union else 0.0


def _fraggle(pred, label) -> float:
    try:
        value = FraggleSim.GetFraggleSimilarity(pred, label)
    except Exception:
        return 0.0
    if isinstance(value, tuple):
        value = value[0]
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return float(value)


def _mces(pred, label, timeout: int = 5) -> tuple[float, float]:
    denom = max(pred.GetNumBonds(), label.GetNumBonds())
    if denom == 0:
        return 0.0, 1.0
    try:
        mcs = rdFMCS.FindMCS(
            [pred, label],
            timeout=timeout,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
    except Exception:
        return float(denom), 0.0
    common = int(mcs.numBonds) if mcs is not None else 0
    return float(denom - common), float(common / denom)


def compute_metrics(pred_smiles: str, label_smiles: str, mces_timeout: int = 5) -> dict:
    """Full SpectraLLM metric suite for one (pred, label) SMILES pair."""
    out = {k: 0.0 for k in METRIC_KEYS}
    pred, label = _mol(pred_smiles), _mol(label_smiles)
    out["validity"] = float(pred is not None)
    if label is None:
        return out
    if pred is None:
        out["mces"] = float(label.GetNumBonds())
        return out

    pred_fp = AllChem.GetMorganFingerprintAsBitVect(pred, radius=2, nBits=2048)
    label_fp = AllChem.GetMorganFingerprintAsBitVect(label, radius=2, nBits=2048)
    tanimoto = float(DataStructs.TanimotoSimilarity(pred_fp, label_fp))
    exact = int(_canonical(pred) == _canonical(label))
    dist, sim = _mces(pred, label, mces_timeout)
    out.update(
        {
            "exact_match": float(exact),
            "tanimoto": tanimoto,
            "cosine": float(DataStructs.CosineSimilarity(pred_fp, label_fp)),
            "maccs_tanimoto": float(
                DataStructs.TanimotoSimilarity(MACCSkeys.GenMACCSKeys(pred), MACCSkeys.GenMACCSKeys(label))
            ),
            "functional_group": _jaccard(_fg_set(pred), _fg_set(label)),
            "fraggle": 1.0 if exact else _fraggle(pred, label),
            "mces": dist,
            "mces_similarity": sim,
            "approx_match_rate": float(tanimoto >= 0.675),
            "acceptable_match_rate": float(tanimoto >= 0.4),
        }
    )
    return out
