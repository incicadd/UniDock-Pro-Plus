#!/usr/bin/env python3
"""Combine udp output PDBQT files into one SDF with the mode-1 pose of each ligand.

Needs RDKit and Meeko, and PDBQT files written from Meeko-prepared ligands (they carry
"REMARK SMILES" / "REMARK SMILES IDX" lines, which are used to restore bond orders and
hydrogens). The PDBQT files are only read.

Each SDF record is named by STRUCTURE_ID and has the properties
    STRUCTURE_ID    file name without "_out.pdbqt" (and without any archive "dir__" prefix)
    SMILES          SMILES from the PDBQT file (aromatic), or its Kekule form with --smiles kekule
    UNIDOCK_SCORE   mode-1 score (REMARK VINA RESULT)
    INTER           mode-1 REMARK INTER
    INTRA           mode-1 REMARK INTRA
    INTER_PER_HEAVY_ATOM  mode-1 REMARK INTER PER HEAVY ATOM (computed from INTER and the
                    heavy atom count for files written before udp printed this line)
    MW              molecular weight (average, with hydrogens)
    NUM_ROT_BONDS   number of rotatable bonds (RDKit)
plus one property per other "REMARK <NAME>: <value>" line in the PDBQT file, e.g. "REMARK ID:   XYZ123"
gives the property ID (lines added at ligand preparation; udp copies them to its output). udp's
score lines, Meeko's "REMARK Flexibility Score:" and REMARKs named like a property above are not
added.
Records are sorted by score, best first: UNIDOCK_SCORE, or INTER or INTER_PER_HEAVY_ATOM with
--sort_by (same names as udp --rank_by). If a STRUCTURE_ID occurs in several inputs (e.g. an
overlapping rerun), only its best-scoring record is kept.

usage: udp_results_to_sdf.py RESULTS_DIR_OR_PDBQT [...] -o hits.sdf [-j N] [--smiles kekule]
                             [--sort_by total|inter|inter_per_heavy_atom]
"""
import argparse
import glob
import io
import os
import sys
from functools import partial
from multiprocessing import Pool

from meeko import PDBQTMolecule, RDKitMolCreate
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

SUFFIX = "_out.pdbqt"
PROPERTIES = ["STRUCTURE_ID", "SMILES", "UNIDOCK_SCORE", "INTER", "INTRA", "INTER_PER_HEAVY_ATOM",
              "MW", "NUM_ROT_BONDS"]
SORT_KEYS = {"total": "UNIDOCK_SCORE", "inter": "INTER", "inter_per_heavy_atom": "INTER_PER_HEAVY_ATOM"}
REMARKS = {"UNIDOCK_SCORE": "REMARK VINA RESULT:", "INTER": "REMARK INTER:",
           "INTRA": "REMARK INTRA:", "INTER_PER_HEAVY_ATOM": "REMARK INTER PER HEAVY ATOM:"}
# REMARK <NAME>: lines written by udp or Meeko (macrocycles), not turned into extra properties
UDP_REMARKS = {"VINA RESULT", "INTER + INTRA", "INTER", "INTRA", "INTER PER HEAVY ATOM",
               "REFLIG_CONTRIB", "Flexibility Score"}


def structure_id(path):
    name = os.path.basename(path)
    if name.endswith(SUFFIX):
        name = name[: -len(SUFFIX)]
    elif name.endswith(".pdbqt"):
        name = name[: -len(".pdbqt")]
    return name.split("__")[-1]


def kekule_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("cannot parse SMILES %s" % smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True)


def convert(path, smiles_style="aromatic", sort_by="total"):
    """Return (score, structure id, molblock with properties) or (None, None, error message)."""
    RDLogger.DisableLog("rdApp.*")
    try:
        with open(path) as f:
            text = f.read()
        smiles, scores, extra = None, {}, {}
        for line in text.splitlines():  # mode 1 only
            if line.startswith("ENDMDL"):
                break
            if line.startswith("REMARK SMILES ") and not line.startswith("REMARK SMILES IDX"):
                smiles = line.split(None, 2)[2].strip()
            for key, remark in REMARKS.items():
                if line.startswith(remark) and key not in scores:
                    scores[key] = line[len(remark):].split()[0]
            if line.startswith("REMARK ") and ":" in line:
                name, value = line[len("REMARK "):].split(":", 1)
                name = name.strip()
                if (name and name not in UDP_REMARKS and name not in PROPERTIES
                        and name not in extra):
                    extra[name] = value.strip()
        if smiles is None:
            return None, None, "no REMARK SMILES line (not prepared with Meeko?)"
        if smiles_style == "kekule":
            smiles = kekule_smiles(smiles)
        for key in ("UNIDOCK_SCORE", "INTER", "INTRA"):
            if key not in scores:
                return None, None, "no %s line" % REMARKS[key]
        pdbqt = PDBQTMolecule(text, name=path, skip_typing=True)
        mols = RDKitMolCreate.from_pdbqt_mol(pdbqt)
        if not mols or mols[0] is None:
            return None, None, "could not rebuild the molecule"
        mol = Chem.Mol(mols[0])
        conf = Chem.Conformer(mol.GetConformer(0))  # mode 1 only
        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=True)
        if "INTER_PER_HEAVY_ATOM" not in scores:
            scores["INTER_PER_HEAVY_ATOM"] = "%.3f" % (float(scores["INTER"])
                                                      / mol.GetNumHeavyAtoms())
        sid = structure_id(path)
        mol.SetProp("_Name", sid)
        mol.SetProp("STRUCTURE_ID", sid)
        mol.SetProp("SMILES", smiles)
        for key in ("UNIDOCK_SCORE", "INTER", "INTRA", "INTER_PER_HEAVY_ATOM"):
            mol.SetProp(key, scores[key])
        mol.SetProp("MW", "%.2f" % Descriptors.MolWt(mol))
        mol.SetProp("NUM_ROT_BONDS", str(rdMolDescriptors.CalcNumRotatableBonds(mol)))
        for name, value in extra.items():
            mol.SetProp(name, value)
        out = io.StringIO()
        writer = Chem.SDWriter(out)
        writer.SetProps(PROPERTIES + list(extra))
        writer.write(mol)
        writer.close()
        return float(scores[SORT_KEYS[sort_by]]), sid, out.getvalue()
    except Exception as e:  # report and go on with the other files
        return None, None, "%s: %s" % (type(e).__name__, e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+",
                    help="udp output directories (all *%s files in them) or PDBQT files" % SUFFIX)
    ap.add_argument("-o", "--output", required=True, help="SDF file to write")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count(),
                    help="number of worker processes (default: all CPUs)")
    ap.add_argument("--smiles", choices=("aromatic", "kekule"), default="aromatic",
                    help="SMILES property: aromatic (as in the PDBQT files, default) or Kekule "
                         "form (explicit single/double bonds)")
    ap.add_argument("--sort_by", choices=tuple(SORT_KEYS), default="total",
                    help="score to sort by and to pick among duplicate STRUCTURE_IDs: total "
                         "(UNIDOCK_SCORE, default), inter (INTER) or inter_per_heavy_atom "
                         "(INTER_PER_HEAVY_ATOM)")
    args = ap.parse_args()

    paths = []
    for inp in args.inputs:
        if os.path.isdir(inp):
            paths += sorted(glob.glob(os.path.join(inp, "*" + SUFFIX)))
        elif os.path.isfile(inp):
            paths.append(inp)
        else:
            sys.exit("ERROR: %s is neither a directory nor a file" % inp)
    if not paths:
        sys.exit("ERROR: no *%s files found" % SUFFIX)

    best, failed, duplicates = {}, 0, 0  # structure id -> (score, molblock)
    work = partial(convert, smiles_style=args.smiles, sort_by=args.sort_by)
    with Pool(max(1, args.jobs)) as pool:
        for path, (score, sid, result) in zip(paths, pool.imap(work, paths, chunksize=16)):
            if score is None:
                failed += 1
                print("WARNING: skipped %s: %s" % (path, result), file=sys.stderr)
                continue
            if sid in best:
                duplicates += 1
                if score >= best[sid][0]:
                    continue
            best[sid] = (score, result)
    records = sorted(best.values(), key=lambda r: r[0])
    with open(args.output, "w") as f:
        for _, block in records:
            f.write(block)
    print("Wrote %d structures to %s" % (len(records), args.output))
    if duplicates:
        print("%d duplicate STRUCTURE_IDs: kept the best-scoring record of each" % duplicates)
    if failed:
        print("%d files skipped (see warnings)" % failed)


if __name__ == "__main__":
    main()
