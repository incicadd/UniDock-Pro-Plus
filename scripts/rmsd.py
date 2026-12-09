#!/usr/bin/env python3
"""Symmetry-corrected, in-place RMSD between a docked pose and the crystal ligand.

No superposition is applied: the question is whether the pose sits where the crystal ligand
sits, not whether it has the same shape. Symmetry is accounted for, so a phenyl ring rotated
by 180 degrees or a swapped pair of carboxylate oxygens is not penalised, those being the same
physical pose.

Both pose and reference are rebuilt the same way, from coordinates plus the component SMILES as
a bond-order template. The pdbqt written by the docking program reorders atoms into its torsion
tree and carries no bond block, so indices cannot be matched positionally; and reading the
reference from its own file instead would risk the two molecules differing in perceived
aromaticity, which makes the substructure match fail.

The element comes from the AutoDock type in columns 78-79, which is not an element symbol: NA
is an acceptor nitrogen rather than sodium, A is aromatic carbon, OA an acceptor oxygen.
"""

import sys

AD_TO_ELEMENT = {
    "A": "C", "C": "C", "CG0": "C", "CG1": "C", "CG2": "C", "CG3": "C",
    "N": "N", "NA": "N", "NS": "N", "NX": "N",
    "O": "O", "OA": "O", "OS": "O", "OX": "O",
    "S": "S", "SA": "S", "P": "P", "F": "F", "Cl": "Cl", "CL": "Cl",
    "Br": "Br", "BR": "Br", "I": "I", "Si": "Si", "SI": "Si", "B": "B",
    "Se": "Se", "SE": "Se", "H": "H", "HD": "H", "HS": "H",
}


def _element(line):
    ad = line[77:79].strip()
    if ad in AD_TO_ELEMENT:
        return AD_TO_ELEMENT[ad]
    name = line[12:16].strip()
    for n in (2, 1):                      # two-letter symbols first
        if name[:n].capitalize() in AD_TO_ELEMENT.values():
            return name[:n].capitalize()
    return None


def pose_blocks(path):
    """Yield one heavy-atom (element, x, y, z) list per MODEL in a pdbqt file."""
    cur, seen_model = [], False
    with open(path) as f:
        for line in f:
            if line.startswith("MODEL"):
                cur, seen_model = [], True
            elif line.startswith(("ATOM", "HETATM")):
                el = _element(line)
                if el is None or el == "H":
                    continue
                try:
                    cur.append((el, float(line[30:38]), float(line[38:46]), float(line[46:54])))
                except ValueError:
                    continue
            elif line.startswith("ENDMDL") and cur:
                yield cur
                cur = []
    if cur and not seen_model:
        yield cur


def mol_from_block(block, smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    xyz = f"{len(block)}\n\n" + "".join(f"{e} {x:.4f} {y:.4f} {z:.4f}\n" for e, x, y, z in block)
    m = Chem.MolFromXYZBlock(xyz)
    if m is None:
        return None
    try:
        rdDetermineBonds.DetermineConnectivity(m)
    except Exception:
        return None
    t = Chem.MolFromSmiles(smiles)
    if t is None:
        return None
    try:
        return AllChem.AssignBondOrdersFromTemplate(t, m)
    except Exception:
        # Template matching fails on some macrocycles. Perceived connectivity is a sufficient
        # fallback: RMSD needs the atom graph and its symmetry, not bond orders, and pose and
        # reference are built by this same function, so both fall back together and stay
        # comparable.
        try:
            Chem.SanitizeMol(m, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE
                             ^ Chem.SANITIZE_SETAROMATICITY)
        except Exception:
            pass
        return m


def crystal_block(sdf):
    """Heavy atoms of the deposited ligand, from the reference sdf."""
    from rdkit import Chem
    m = Chem.MolFromMolFile(sdf, removeHs=False, sanitize=False)
    if m is None:
        return None
    conf = m.GetConformer()
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        out.append((a.GetSymbol(), p.x, p.y, p.z))
    return out


def rmsd_to_crystal(pose_pdbqt, crystal_sdf, smiles, first_only=True):
    """(first pose RMSD, best pose RMSD), symmetry-corrected, without superposition."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolAlign
    RDLogger.DisableLog("rdApp.*")
    cb = crystal_block(crystal_sdf)
    if not cb:
        return None, None
    ref = mol_from_block(cb, smiles)
    if ref is None:
        return None, None
    vals = []
    for block in pose_blocks(pose_pdbqt):
        probe = mol_from_block(block, smiles)
        if probe is None:
            vals.append(None)
        else:
            try:
                vals.append(rdMolAlign.CalcRMS(probe, ref))
            except Exception:
                vals.append(None)
        if first_only and vals and vals[0] is not None:
            break
    good = [v for v in vals if v is not None]
    return (vals[0] if vals else None), (min(good) if good else None)


if __name__ == "__main__":
    f, b = rmsd_to_crystal(sys.argv[1], sys.argv[2], sys.argv[3],
                           first_only=(len(sys.argv) < 5))
    print(f"{f if f is None else round(f, 3)}\t{b if b is None else round(b, 3)}")
