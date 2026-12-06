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


def load_contacts():
    """{(target, mode): vector} of atom-pair contact counts, if they have been computed."""
    import gzip
    p = os.environ.get("CONTACT_FILE", f"{VHQ}/contact_features.tsv.gz")
    if not os.path.exists(p):
        return {}, []
    out = {}
    with gzip.open(p, "rt") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        names = hdr[2:]
        for line in f:
            p2 = line.rstrip("\n").split("\t")
            if len(p2) != len(hdr):
                continue
            try:
                out[(p2[0], int(p2[1]))] = np.asarray([float(x) for x in p2[2:]],
                                                      dtype=np.float32)
            except ValueError:
                continue
    return out, names


def load():
    per = {}
    for r in csv.DictReader(open(MODES), delimiter="\t"):
        try:
            d = dict(rm=float(r["rmsd"]), inter=float(r["inter"]), intra=float(r["intra"]),
                     ee=float(r["e_elec"]), ed=float(r["e_desolv"]),
                     res=float(r["resolution"]), eff=float(r["nrot_eff"]),
                     q=int(r["net_charge"]), vina=float(r["vina"]),
                     mode=int(r["mode"]), tgt=r["target"])
        except (ValueError, TypeError, KeyError):
            continue
        per.setdefault(r["target"], []).append(d)
    return {k: v for k, v in per.items() if len(v) >= 2}


CONTACTS, CONTACT_NAMES = {}, []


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
    if CONTACTS:
        cs = [CONTACTS.get((m["tgt"], m["mode"])) for m in modes]
        cs = [c if c is not None else np.zeros(len(CONTACT_NAMES), dtype=np.float32)
              for c in cs]
        cmean = np.mean(cs, axis=0)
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
        # contact histogram, raw and relative to this target's mean. The relative form is what
        # the ranking needs: the absolute number of contacts is a property of the ligand, the
        # same for every one of its poses, while the difference between poses is the signal.
        if CONTACTS:
            c = CONTACTS.get((m["tgt"], m["mode"]))
            if c is None:
                c = np.zeros(len(CONTACT_NAMES), dtype=np.float32)
            row.extend(c.tolist())
            row.extend((c - cmean).tolist())
        X.append(row)
    return np.asarray(X, dtype=float)


def main():
    global CONTACTS, CONTACT_NAMES
    # Restricting evaluation to a fixed list of targets, while training on everything, makes
    # two runs comparable when the underlying pose sets differ. Retaining more modes changes
    # which targets have a near-native pose at all, so a bare count conflates a change in the
    # ranker with a change in what was there to be ranked.
    subset = None
    sp = os.environ.get("EVAL_SUBSET")
    if sp and os.path.exists(sp):
        subset = {l.strip() for l in open(sp) if l.strip()}
    per = load()
    CONTACTS, CONTACT_NAMES = load_contacts()
    print(f"contact features: {len(CONTACT_NAMES)} per pose, "
          f"{len(CONTACTS)} poses covered" if CONTACTS else
          "contact features: none found, using score components only", flush=True)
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

        Every pose within 2 A of the deposited ligand counts as correct, not only the single
        closest. Treating one pose as the answer penalises the model for choosing an equally
        good alternative, and the more modes are retained the more often several qualify: at
        50 modes that mis-specification cost more than the extra candidates gained.

        The number of passes scales with the number of poses, so that retaining more modes
        does not quietly reduce the optimisation each target receives. Training on 50-mode
        data at the 20-mode budget scored 710 against 844 on identical targets, which is how
        the omission showed itself.
        """
        groups = []
        for t in train_targets:
            modes = per[t]
            X = torch.tensor(features(modes), dtype=torch.float32)
            rms = torch.tensor([m["rm"] for m in modes], dtype=torch.float32)
            if bool((rms <= 2.0).any()) and X.shape[0] >= 2:
                groups.append((X, rms))
        if not groups:
            return None
        dim = groups[0][0].shape[1]
        allX = torch.cat([g[0] for g in groups])
        mu, sd = allX.mean(0), allX.std(0).clamp_min(1e-6)
        net = nn.Sequential(nn.Linear(dim, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(),
                            nn.Linear(24, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        # Scaling passes with the pose count was meant to keep the optimisation per target
        # constant as more modes are retained. It is overridable because the two changes were
        # first made together and could not be told apart: at 20 modes, where the scaling is
        # inactive, the loss change alone gained 37 targets, while at 50 modes the pair lost 53.
        mean_modes = allX.shape[0] / max(len(groups), 1)
        scale = float(os.environ.get("EPOCH_SCALE", "1"))
        epochs = max(12, int(round(12 * (mean_modes / 20.0) ** scale)))
        order = list(range(len(groups)))
        for epoch in range(epochs):
            random.Random(epoch).shuffle(order)
            for i in order:
                X, rms = groups[i]
                s_out = net((X - mu) / sd).squeeze(-1)
                # cross-entropy against the set of acceptable poses: the probability mass the
                # model puts on any pose within 2 A should be high, whichever one it picks
                logp = torch.log_softmax(-s_out, dim=0)
                good = (rms <= 2.0)
                loss = -torch.logsumexp(logp[good], dim=0)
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
        if bundle is None:
            continue
        b = l = e = r = 0
        scored = 0
        for t in test:
            if subset is not None and t not in subset:
                continue
            scored += 1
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
        per_fold.append((scored, b, e, l, r))
        print(f"  fold {f+1}: {scored} targets   baseline {b}   +elec {e}   learned {l}"
              f"   reachable {r}", flush=True)

    n = sum(p[0] for p in per_fold)
    print(f"\nwithin 2 A of the deposited pose, over {n} targets"
          f"{' (restricted set)' if subset is not None else ''}:")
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
