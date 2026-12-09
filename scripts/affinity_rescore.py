#!/usr/bin/env python3
"""Rerank docked poses with the affinity model, as shipped.

UniDock-Pro+ ranks by its own score. This reranks a docking run by

    score - w * predicted_affinity

where the prediction comes from a network trained on 9665 crystallographic protein-ligand
complexes labelled with binding constants measured for that ligand against that protein. No
decoy of any kind appears in the training data, so the model cannot have learned the
construction of any particular decoy set.

The default weight is 1.0. It was chosen before the benchmark on the grounds that equal
weighting needs no reference to a decoy set, and it turned out to lie within 0.003 of the
measured optimum over 102 DUD-E targets while being far more consistent than the tuned value.

What to expect, honestly. On DUD-E, 102 targets, mean BEDROC(alpha=80.5) rises from 0.207 to
0.269, improving 91 targets. On an independently constructed decoy set (DEKOIS 2.0) over the
17 proteins the two benchmarks share, the same term gives +0.025 rather than +0.062, which is
not individually significant at that sample size. Roughly half the DUD-E gain is attributable
to that benchmark's decoy construction. Treat +0.025 as the defensible expectation and the
DUD-E figure as an upper bound.

Usage:
    affinity_rescore.py --receptor rec.pdbqt --poses out_dir [--weight 1.0]
    affinity_rescore.py --receptor rec.pdbqt --poses one_out.pdbqt
"""

import argparse, csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "models", "affinity_v1.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receptor", required=True, help="receptor PDBQT used for the docking")
    ap.add_argument("--poses", required=True,
                    help="a *_out.pdbqt file, or a directory of them")
    ap.add_argument("--weight", type=float, default=1.0,
                    help="weight on the predicted affinity (default 1.0)")
    ap.add_argument("--model", default=os.environ.get("UDPP_AFFINITY_MODEL", DEFAULT_MODEL))
    ap.add_argument("--out", default="-", help="output TSV, or - for stdout")
    ap.add_argument("--features", default=os.environ.get("UDPP_FEATURE_PATH", ""),
                    help="directory holding contact_features.py and vina_score.py")
    a = ap.parse_args()

    if a.features:
        sys.path.insert(0, a.features)
    sys.path.insert(0, HERE)
    try:
        import numpy as np
        import torch
        import torch.nn as nn
        from contact_features import histogram
        from vina_score import load_receptor, parse_pdbqt_atoms, type_atoms
        from rmsd import AD_TO_ELEMENT
    except ImportError as e:
        sys.exit(f"missing dependency: {e}\n"
                 "needs numpy, torch, rdkit, scipy and the feature modules; point --features "
                 "at the directory holding contact_features.py if they are not alongside "
                 "this script")

    if not os.path.exists(a.model):
        sys.exit(f"no model at {a.model}")
    d = torch.load(a.model, weights_only=False)
    net = nn.Sequential(nn.Linear(len(d["names"]), 64), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    net.load_state_dict(d["state"])
    net.eval()
    mu, sd = d["mu"], d["sd"]

    rx, rt, rtree = load_receptor(a.receptor)
    ratoms, _ = parse_pdbqt_atoms(a.receptor)
    rel = [AD_TO_ELEMENT.get(x[1].strip(), x[1].strip().capitalize()) for x in ratoms]

    files = ([a.poses] if os.path.isfile(a.poses)
             else sorted(glob.glob(os.path.join(a.poses, "*_out.pdbqt"))))
    if not files:
        sys.exit(f"no pose files found at {a.poses}")

    rows = []
    for f in files:
        score = None
        with open(f, errors="replace") as fh:
            for line in fh:
                if line.startswith("REMARK") and "VINA RESULT" in line.upper():
                    for p in line.split():
                        try:
                            score = float(p)
                            break
                        except ValueError:
                            continue
                    break
        if score is None:
            continue
        try:
            models = parse_pdbqt_atoms(f, models=True)
        except Exception:
            continue
        if not models:
            continue
        atoms, ph = models[0]
        lxyz, _ = type_atoms(atoms, ph)
        lel = [AD_TO_ELEMENT.get(x[1].strip(), x[1].strip().capitalize()) for x in atoms]
        h = histogram(lxyz, lel, rx, rel, rtree)
        feat = [score, 0.0, 0.0, float(h.sum())] + list(h)
        with torch.no_grad():
            x = (np.asarray([feat], dtype=np.float32) - mu) / sd
            aff = float(net(torch.tensor(x)).squeeze())
        name = os.path.basename(f).replace("_out.pdbqt", "")
        rows.append((score - a.weight * aff, name, score, aff))

    rows.sort()
    out = sys.stdout if a.out == "-" else open(a.out, "w")
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(["rank", "ligand", "combined", "udpp_score", "predicted_paffinity"])
    for i, (comb, name, score, aff) in enumerate(rows, 1):
        w.writerow([i, name, f"{comb:.4f}", f"{score:.4f}", f"{aff:.3f}"])
    if out is not sys.stdout:
        out.close()
        print(f"{len(rows)} ligands reranked -> {a.out}")


if __name__ == "__main__":
    main()
