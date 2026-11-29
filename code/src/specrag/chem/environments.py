"""Local atomic environment extraction for peak-structure evidence.

Realizes the NMR-Solver insight that an NMR shift is governed by an atom's local
chemical environment (radius 1-2 bonds). Each symmetry-unique carbon is described by
a canonical, center-rooted SMILES of its radius-r neighborhood; that string is the
"local structure" unit onto which spectral peaks are mapped.
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover - minimal environments without rdkit
    Chem = None


@dataclass
class CarbonEnvironment:
    """A symmetry-unique carbon local environment within a molecule."""

    klass: int
    env: str
    n_hydrogens: int
    aromatic: bool
    prior_c: float
    prior_h: float | None


def _mol(smiles: str):
    if Chem is None or not smiles:
        return None
    return Chem.MolFromSmiles(str(smiles))


def atom_environment(mol, atom_idx: int, radius: int = 2) -> str:
    """Return a canonical, center-rooted SMILES of an atom's radius-r neighborhood."""
    if Chem is None or mol is None:
        return ""
    atom = mol.GetAtomWithIdx(atom_idx)
    bonds = ()
    for current in range(radius, 0, -1):
        bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, current, atom_idx)
        if bonds:
            break
    if not bonds:
        # isolated heavy atom (e.g. methane carbon): describe the atom itself.
        suffix = "ar" if atom.GetIsAromatic() else ""
        return f"[{atom.GetSymbol()}{suffix}H{atom.GetTotalNumHs()}]"
    amap: dict[int, int] = {}
    submol = Chem.PathToSubmol(mol, bonds, atomMap=amap)
    root = amap.get(atom_idx, -1)
    for _attempt in range(2):
        try:
            if root >= 0:
                return Chem.MolToSmiles(submol, rootedAtAtom=root, canonical=True)
            return Chem.MolToSmiles(submol, canonical=True)
        except Exception:
            # Submol extraction can leave dangling bond/atom stereo referencing atoms
            # outside the fragment ("bad bond stereo"); clear stereo and retry once.
            for bond in submol.GetBonds():
                bond.SetStereo(Chem.BondStereo.STEREONONE)
            for sub_atom in submol.GetAtoms():
                sub_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    suffix = "ar" if atom.GetIsAromatic() else ""
    return f"[{atom.GetSymbol()}{suffix}H{atom.GetTotalNumHs()}]"


def coarse_carbon_shift_prior(atom) -> float:
    """A rough 13C shift prior from local bonding, used only to seed peak assignment."""
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        bond_type = bond.GetBondType()
        if bond_type == Chem.BondType.DOUBLE and other.GetSymbol() == "O":
            return 195.0
        if bond_type == Chem.BondType.DOUBLE and other.GetSymbol() == "N":
            return 160.0
        if bond_type == Chem.BondType.TRIPLE and other.GetSymbol() == "N":
            return 118.0
    if atom.GetIsAromatic():
        return 128.0
    if any(bond.GetBondType() == Chem.BondType.DOUBLE for bond in atom.GetBonds()):
        return 125.0
    if any(neighbor.GetSymbol() in {"O", "N", "S", "F", "Cl", "Br", "I"} for neighbor in atom.GetNeighbors()):
        return 62.0
    return 25.0


def coarse_proton_shift_prior(atom) -> float | None:
    """A rough 1H shift prior for the hydrogen(s) attached to a carbon."""
    if atom.GetTotalNumHs() == 0:
        return None
    if atom.GetIsAromatic():
        return 7.2
    if any(bond.GetBondType() == Chem.BondType.DOUBLE for bond in atom.GetBonds()):
        return 5.6
    if any(neighbor.GetSymbol() in {"O", "N", "S", "F", "Cl", "Br", "I"} for neighbor in atom.GetNeighbors()):
        return 3.6
    return 1.3


def carbon_environments(smiles: str, radius: int = 2) -> list[CarbonEnvironment]:
    """Return one local environment per symmetry-unique carbon in the molecule."""
    mol = _mol(smiles)
    if mol is None:
        return []
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen: set[int] = set()
    environments: list[CarbonEnvironment] = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        klass = int(ranks[atom.GetIdx()])
        if klass in seen:
            continue
        seen.add(klass)
        environments.append(
            CarbonEnvironment(
                klass=klass,
                env=atom_environment(mol, atom.GetIdx(), radius=radius),
                n_hydrogens=int(atom.GetTotalNumHs()),
                aromatic=bool(atom.GetIsAromatic()),
                prior_c=coarse_carbon_shift_prior(atom),
                prior_h=coarse_proton_shift_prior(atom),
            )
        )
    return environments
