#!/usr/bin/env python3
"""Atom-pair contact histograms for each docked pose.

The learned ranker trained on udp's own score components recovered 46 of the 510 targets whose
near-native pose was found and then not chosen -- 9% of the gap. Those features are five
precomputed energies, so the model can reweight the scoring function but cannot see anything it
does not already express. The rescorers that do substantially better in the literature work
from a representation of the contacts themselves.

This computes that representation: for every pose, the number of ligand-atom to receptor-atom
pairs in each combination of ligand element, receptor element and distance shell. It is the
RF-Score construction with distance resolved into shells rather than a single 12 A count, which
matters here because the question is which of several poses of one ligand is right, and those
poses differ in how contacts are distributed rather than in how many there are.

Counts are left unnormalised. Within a target the ligand is fixed, so its atom count is
constant and cannot bias the comparison; the ranker only ever compares poses of one ligand.
"""

import csv, os, sys
import numpy as np

sys.path.insert(0, "/home/mn1/vhq_benchmark/scripts")
from vina_score import load_receptor, parse_pdbqt_atoms, type_atoms
from rmsd import AD_TO_ELEMENT

VHQ = "/home/mn1/vhq_benchmark"
LARGE_SET = os.environ.get("LARGE_SET", f"{VHQ}/large_set.tsv")
NSHARD = int(os.environ.get("NSHARD", "1"))
SHARD = int(os.environ.get("SHARD", "0"))
BIG = os.environ.get("BIG", "/actyon__tauto/Actyon/vhq_large")
RUNS_DIR = os.environ.get("RUNS_DIR", f"{BIG}/runs")
OUT = os.environ.get("CONTACT_OUT", f"{VHQ}/contact_features.tsv.gz")

LIG_TYPES = ["C", "N", "O", "S", "P", "X"]        # X: F, Cl, Br, I and anything else
REC_TYPES = ["C", "N", "O", "S"]
SHELLS = [(0.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 8.0)]
HALOGENS = {"F", "Cl", "Br", "I"}


def bucket(el, table):
    if el in table:
        return table.index(el)
    if el in HALOGENS and "X" in table:
        return table.index("X")
    return table.index("X") if "X" in table else None


def histogram(lxyz, lel, rxyz, rel, rtree):
    """Counts indexed by ligand type, receptor type and distance shell."""
    h = np.zeros((len(LIG_TYPES), len(REC_TYPES), len(SHELLS)), dtype=np.float32)
    cutoff = SHELLS[-1][1]
    for i in range(len(lxyz)):
        li = bucket(lel[i], LIG_TYPES)
        if li is None:
            continue
        near = rtree.query_ball_point(lxyz[i], cutoff)
        if not near:
            continue
        near = np.asarray(near, dtype=int)
        d = np.linalg.norm(rxyz[near] - lxyz[i], axis=1)
        for k, j in enumerate(near):
            rj = bucket(rel[j], REC_TYPES)
            if rj is None:
                continue
            dist = d[k]
            for s, (lo, hi) in enumerate(SHELLS):
                if lo <= dist < hi:
                    h[li, rj, s] += 1.0
                    break
    return h.reshape(-1)


def main():
    print("resolved inputs: " + ", ".join([
        f"LARGE_SET={LARGE_SET}",
        f"BIG={BIG}",
        f"RUNS_DIR={RUNS_DIR}",
    ]), flush=True)
    import gzip
    rows = list(csv.DictReader(open(LARGE_SET), delimiter="\t"))
    n_feat = len(LIG_TYPES) * len(REC_TYPES) * len(SHELLS)
    names = [f"c_{l}_{r}_{s}" for l in LIG_TYPES for r in REC_TYPES
             for s in range(len(SHELLS))]
    out = gzip.open(OUT, "wt")
    out.write("target\tmode\t" + "\t".join(names) + "\n")
    done = skipped = 0
    if NSHARD > 1:
        rows = [r for i, r in enumerate(rows) if i % NSHARD == SHARD]
    for n, r in enumerate(rows, 1):
        tag = f"{r['pdb_id']}_{r['comp_id']}_{r['asym']}"
        pose = f"{BIG}/runs/{tag}/ligand_crystal_out.pdbqt"
        prep = f"{BIG}/prep/{tag}"
        if not os.path.exists(pose):
            skipped += 1
            continue
        try:
            rx, rt, rtree = load_receptor(f"{prep}/receptor.pdbqt")
            ratoms, _ = parse_pdbqt_atoms(f"{prep}/receptor.pdbqt")
            rel = [AD_TO_ELEMENT.get(a[1].strip(), a[1].strip().capitalize()) for a in ratoms]
            for mi, (atoms, ph) in enumerate(parse_pdbqt_atoms(pose, models=True)):
                lxyz, _ = type_atoms(atoms, ph)
                lel = [AD_TO_ELEMENT.get(a[1].strip(), a[1].strip().capitalize())
                       for a in atoms]
                h = histogram(lxyz, lel, rx, rel, rtree)
                out.write(f"{tag}\t{mi}\t" + "\t".join(f"{v:.0f}" for v in h) + "\n")
            done += 1
        except Exception:
            skipped += 1
        if n % 200 == 0:
            out.flush()
            print(f"  {n}/{len(rows)}  done={done} skipped={skipped}", flush=True)
    out.close()
    print(f"CONTACTS_DONE {done} targets, {skipped} skipped, {n_feat} features per pose")


if __name__ == "__main__":
    main()
