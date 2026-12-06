#!/usr/bin/env python3
"""Train a model to pick the near-native pose from udp's output, instead of adding a term.

Needs PyTorch and NumPy. Reads one TSV describing the retained binding modes of a set of
re-docked crystal complexes, one row per pose:

    target        complex identifier; poses of one target are ranked against each other
    rmsd          symmetry-corrected RMSD of the pose to the deposited ligand
    inter, intra  the score components udp writes as REMARK INTER and REMARK INTRA
    e_elec        electrostatic energy of the pose (udp --elec_weight writes REMARK ELEC)
    e_desolv      AutoDock4 desolvation energy, optional; zero if unavailable
    resolution, nrot_eff, net_charge   per-target annotations used as context features

Reports the fraction of targets whose selected pose lies within 2 A of the deposited one,
for udp's own choice, for udp plus electrostatics, and for the trained ranker, under
five-fold cross-validation grouped by target.

Five hand-built terms were tested on this data before this -- directional hydrogen bonds,
differentiated sulfur radii, an ionic term, AutoDock4 desolvation, and electrostatics with
derived partial charges. The best of them is worth about one percentage point, on pose
selection only. The diagnosis behind that is consistent: the search reaches a near-native pose
for roughly 85% of targets and the function selects one for 55%, so the deficit is in ranking.

This trains a model to do the ranking instead. The task is posed exactly as the failure is
measured: within one target, given the modes the search produced, choose the one closest to the
deposited pose. Features are the score components the program already computes plus the two
omitted terms, so the model is asked only to recombine information already present -- not to
see something new.

Two guards against fooling ourselves:

  grouping    train and test never share a target, because poses of one ligand are not
              independent of one another
  baseline    the comparison is the program's own choice on the same targets, not a random
              or average-case reference

Reported is the fraction of targets whose selected pose lies within 2 A, which is the same
quantity every other experiment here reports.
"""

import csv, os, random, sys
import numpy as np

VHQ = "/home/mn1/vhq_benchmark"
MODES = os.environ.get("LEARN_INPUT", f"{VHQ}/rescore_large_partial.tsv")
W_EL, W_DS = 0.1406, 0.1322


def load():
    per = {}
    for r in csv.DictReader(open(MODES), delimiter="\t"):
        try:
            d = dict(rm=float(r["rmsd"]), inter=float(r["inter"]), intra=float(r["intra"]),
                     ee=float(r["e_elec"]), ed=float(r["e_desolv"]),
                     res=float(r["resolution"]), eff=float(r["nrot_eff"]),
                     q=int(r["net_charge"]), vina=float(r["vina"]))
        except (ValueError, TypeError, KeyError):
            continue
        per.setdefault(r["target"], []).append(d)
    return {k: v for k, v in per.items() if len(v) >= 2}


def features(modes):
    """Per-pose features, with within-target context the raw numbers do not carry.

    A pose's absolute score says little; what matters is how it compares with the other modes
    of the same ligand, so each term appears both raw and as a deviation from that target's
    mean. Without the relative form the model can only learn a global threshold, which is what
    a fixed weight already does.
    """
    X = []
    arr = {k: np.asarray([m[k] for m in modes], dtype=float)
           for k in ("inter", "intra", "ee", "ed")}
    mean = {k: v.mean() for k, v in arr.items()}
    sd = {k: (v.std() or 1.0) for k, v in arr.items()}
    n = len(modes)
    for i, m in enumerate(modes):
        row = []
        for k in ("inter", "intra", "ee", "ed"):
            row.append(m[k])
            row.append((m[k] - mean[k]) / sd[k])
        row += [m["eff"], m["res"], abs(m["q"]), float(n),
                m["inter"] / max(abs(m["intra"]) + 1.0, 1.0)]
        X.append(row)
    return np.asarray(X, dtype=float)


def main():
    per = load()
    targets = sorted(per)
    print(f"{len(targets)} targets, {sum(len(v) for v in per.values())} poses", flush=True)
    rng = random.Random(20261206)
    rng.shuffle(targets)
    folds = 5
    cut = [targets[i::folds] for i in range(folds)]

    import torch
    import torch.nn as nn
    torch.manual_seed(0)

    def train_fold(train_targets):
        """A small network scoring one pose at a time, trained to rank within a target.

        The loss is a softmax over each target's own modes against the lowest-RMSD one, which
        states the task directly: of the poses this search produced, pick the right one. Fitting
        RMSD as a regression would spend most of its capacity on distinguishing a 6 A pose from
        an 8 A pose, a distinction nobody needs.
        """
        groups = []
        for t in train_targets:
            modes = per[t]
            X = torch.tensor(features(modes), dtype=torch.float32)
            rms = torch.tensor([m["rm"] for m in modes], dtype=torch.float32)
            groups.append((X, rms))
        dim = groups[0][0].shape[1]
        mu = torch.cat([g[0] for g in groups]).mean(0)
        sd = torch.cat([g[0] for g in groups]).std(0).clamp_min(1e-6)
        net = nn.Sequential(nn.Linear(dim, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(),
                            nn.Linear(24, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        order = list(range(len(groups)))
        for epoch in range(12):
            random.Random(epoch).shuffle(order)
            for i in order:
                X, rms = groups[i]
                if X.shape[0] < 2:
                    continue
                s = net((X - mu) / sd).squeeze(-1)
                # the best pose should receive the lowest score, so rank on its negation
                tgt = int(torch.argmin(rms))
                loss = nn.functional.cross_entropy((-s).unsqueeze(0), torch.tensor([tgt]))
                opt.zero_grad(); loss.backward(); opt.step()
        return net, mu, sd

    def predict(bundle, modes):
        net, mu, sd = bundle
        X = torch.tensor(features(modes), dtype=torch.float32)
        with torch.no_grad():
            return net((X - mu) / sd).squeeze(-1).numpy()

    base_ok = learned_ok = elec_ok = 0
    reach_ok = 0
    per_fold = []
    for f in range(folds):
        test = set(cut[f])
        train = [t for t in targets if t not in test]
        bundle = train_fold(train)
        b = l = e = r = 0
        for t in test:
            modes = per[t]
            pred = predict(bundle, modes)
            rms = [m["rm"] for m in modes]
            base = min(range(len(modes)), key=lambda i: modes[i]["inter"] + modes[i]["intra"])
            el = min(range(len(modes)),
                     key=lambda i: modes[i]["inter"] + modes[i]["intra"]
                     + 0.5 * W_EL * modes[i]["ee"])
            lr = int(np.argmin(pred))
            b += rms[base] <= 2.0
            e += rms[el] <= 2.0
            l += rms[lr] <= 2.0
            r += min(rms) <= 2.0
        base_ok += b; learned_ok += l; elec_ok += e; reach_ok += r
        per_fold.append((len(test), b, e, l, r))
        print(f"  fold {f+1}: {len(test)} targets   baseline {b}   +elec {e}   learned {l}"
              f"   reachable {r}", flush=True)

    n = len(targets)
    print(f"\nwithin 2 A of the deposited pose, over all {n} targets:")
    print(f"   program's own choice      {base_ok:5}  ({100*base_ok/n:.1f}%)")
    print(f"   + electrostatics (w=0.5)  {elec_ok:5}  ({100*elec_ok/n:.1f}%)")
    print(f"   learned ranker            {learned_ok:5}  ({100*learned_ok/n:.1f}%)")
    print(f"   ceiling, pose reachable   {reach_ok:5}  ({100*reach_ok/n:.1f}%)")
    gain = learned_ok - base_ok
    closed = (100.0 * gain / (reach_ok - base_ok)) if reach_ok > base_ok else float("nan")
    print(f"\n   learned gain over baseline: {gain:+}  "
          f"({closed:.0f}% of the gap to what the search reached)")
    print("LEARN_DONE")


if __name__ == "__main__":
    main()
