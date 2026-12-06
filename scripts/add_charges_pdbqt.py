#!/usr/bin/env python3
"""Write partial charges into the charge column of a pdbqt file.

udp's electrostatic rescoring reads the charges the pdbqt carries. OpenBabel writes zeros
there unless partial charges are requested, so without this step the term evaluates to exactly
zero and looks like a term that does not help.

Receptor charges come from the per-residue table derived from the Chemical Component
Dictionary; ligand charges are Gasteiger, computed from the SMILES given as a template or from
the file's own perceived connectivity. Hydrogen charges are summed onto their heavy atom,
because the scoring works on heavy atoms.
"""

import sys, os
sys.path.insert(0, "/home/mn1/vhq_benchmark/scripts")


def rewrite(path, charges, out_path=None):
    """charges: list aligned with the non-hydrogen ATOM/HETATM records, in file order."""
    lines = open(path).read().split("\n")
    out, k = [], 0
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            tail = line[76:79].strip().upper()
            if tail in ("H", "HD", "HS", "HN"):
                out.append(line)
                continue
            q = charges[k] if k < len(charges) else 0.0
            k += 1
            # the charge field occupies columns 70-76, written right-aligned to three decimals
            line = f"{line[:70]}{q:6.3f}{line[76:]}"
        out.append(line)
    open(out_path or path, "w").write("\n".join(out))
    return k


def receptor(path, out_path=None):
    from sulfur_desolv import receptor_partial_charges
    n = sum(1 for l in open(path)
            if l.startswith(("ATOM", "HETATM")) and l[76:79].strip().upper()
            not in ("H", "HD", "HS", "HN"))
    q, miss = receptor_partial_charges(path, n)
    written = rewrite(path, list(q), out_path)
    return written, float(sum(q)), miss


def ligand(path, smiles=None, out_path=None):
    from rmsd import pose_blocks, mol_from_block
    from charges import ligand_charges
    blocks = list(pose_blocks(path))
    if not blocks:
        return 0, 0.0
    m = mol_from_block(blocks[0], smiles) if smiles else None
    if m is None:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdDetermineBonds
        RDLogger.DisableLog("rdApp.*")
        b = blocks[0]
        xyz = f"{len(b)}\n\n" + "".join(f"{e} {x:.4f} {y:.4f} {z:.4f}\n" for e, x, y, z in b)
        m = Chem.MolFromXYZBlock(xyz)
        if m is not None:
            for chg in (0, 1, -1):
                try:
                    mm = Chem.Mol(m); rdDetermineBonds.DetermineBonds(mm, charge=chg)
                    m = mm; break
                except Exception:
                    continue
    if m is None:
        return 0, 0.0
    q = ligand_charges(m)
    if q is None:
        return 0, 0.0
    written = rewrite(path, q, out_path)
    return written, float(sum(q))


if __name__ == "__main__":
    kind, path = sys.argv[1], sys.argv[2]
    smi = sys.argv[3] if len(sys.argv) > 3 else None
    if kind == "receptor":
        n, net, miss = receptor(path)
        print(f"{path}: {n} atoms charged, net {net:+.2f} e, {miss} unrecognised")
    else:
        n, net = ligand(path, smi)
        print(f"{path}: {n} atoms charged, net {net:+.2f} e")
