"""RDKit-backed structural annotations for indexed molecules."""

from __future__ import annotations

import numpy as np

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import BRICS, Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover - fallback for minimal environments
    Chem = None
    BRICS = None
    Descriptors = None
    MurckoScaffold = None


FUNCTIONAL_GROUP_SMARTS = {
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
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "nitrile": "[NX1]#[CX2]",
    "sulfide": "[#16X2H0]",
    "thiol": "[#16X2H]",
}


def _mol(smiles: str):
    if Chem is None or not smiles:
        return None
    return Chem.MolFromSmiles(str(smiles))


def canonicalize_smiles(smiles: str) -> str:
    """Return RDKit canonical SMILES, falling back to the raw string."""
    mol = _mol(smiles)
    if mol is None:
        return str(smiles or "")
    return Chem.MolToSmiles(mol, canonical=True)


def match_functional_groups(smiles: str) -> dict[str, int]:
    """Return binary functional-group matches keyed by label."""
    mol = _mol(smiles)
    result = {name: 0 for name in FUNCTIONAL_GROUP_SMARTS}
    if mol is None or Chem is None:
        return result
    for name, smarts in FUNCTIONAL_GROUP_SMARTS.items():
        pattern = Chem.MolFromSmarts(smarts)
        result[name] = int(pattern is not None and mol.HasSubstructMatch(pattern))
    return result


def extract_brics_fragments(smiles: str) -> list[str]:
    """Return sorted BRICS fragments for a molecule."""
    mol = _mol(smiles)
    if mol is None or BRICS is None:
        return []
    try:
        return sorted(BRICS.BRICSDecompose(mol))
    except Exception:
        return []


def extract_murcko_scaffold(smiles: str) -> str:
    """Return Bemis-Murcko scaffold SMILES."""
    mol = _mol(smiles)
    if mol is None or MurckoScaffold is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def molecular_weight(smiles: str) -> float | None:
    """Return exact-ish molecular weight from RDKit descriptors."""
    mol = _mol(smiles)
    if mol is None or Descriptors is None:
        return None
    value = Descriptors.MolWt(mol)
    if np.isnan(value):
        return None
    return float(value)
