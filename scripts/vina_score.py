#!/usr/bin/env python3
"""A faithful reimplementation of the intermolecular Vina score, for term experiments.

Testing a change to an atom radius cannot be done by adding a term: the radius enters every
distance-dependent term through the optimal distance, so the score has to be recomputed. This
module reproduces the program's own intermolecular score from the pose and receptor files, which
makes it possible to alter one parameter and re-select poses without rebuilding the program.

Everything here is transcribed from the source rather than from memory:

  weights            main/main.cpp:694
  term parameters    lib/scoring_function.h:25  gauss(0, 0.5, 8), gauss(3, 2.0, 8),
                     repulsion(0, 8), hydrophobic(0.5, 1.5, 8), non_dir_h_bond(-0.7, 0, 8)
  functional forms   lib/potentials.h
  optimal distance   xs_radius(t1) + xs_radius(t2), lib/potentials.h:26
  radii              xs_vdw_radii, lib/atom_constants.h

The implementation is checked against REMARK INTER in the pose files before use; without that
agreement a radius experiment measures the reimplementation rather than the radius.
"""

import math
import numpy as np

W_GAUSS1 = -0.035579
W_GAUSS2 = -0.005156
W_REPULSION = 0.840245
W_HYDROPHOBIC = -0.035069
W_HBOND = -0.587439
CUTOFF = 8.0

# XS types, in the order the source declares them
C_H, C_P, N_P, N_D, N_A, N_DA, O_P, O_D, O_A, O_DA, S_P, P_P, F_H, Cl_H, Br_H, I_H, Si, At, Met_D \
    = range(19)

XS_RADIUS = {C_H: 1.9, C_P: 1.9, N_P: 1.8, N_D: 1.8, N_A: 1.8, N_DA: 1.8,
             O_P: 1.7, O_D: 1.7, O_A: 1.7, O_DA: 1.7, S_P: 2.0, P_P: 2.1,
             F_H: 1.5, Cl_H: 1.8, Br_H: 2.0, I_H: 2.2, Si: 2.2, At: 2.3, Met_D: 1.2}

HYDROPHOBIC = {C_H, F_H, Cl_H, Br_H, I_H}
ACCEPTOR = {N_A, N_DA, O_A, O_DA}
DONOR = {N_D, N_DA, O_D, O_DA, Met_D}

METALS = {"MG", "MN", "ZN", "CA", "FE", "CU", "NI", "CO", "CD", "HG", "NA", "K"}


def slope_step(x_bad, x_good, x):
    if x_bad < x_good:
        if x <= x_bad:
            return 0.0
        if x >= x_good:
            return 1.0
    else:
        if x >= x_bad:
            return 0.0
        if x <= x_good:
            return 1.0
    return (x - x_bad) / (x_good - x_bad)


def xs_type(ad, has_polar_h, bonded_hetero):
    """XS type from the AutoDock type, whether a polar hydrogen is attached, and whether a
    carbon has a heteroatom neighbour -- the three facts Vina's typing depends on."""
    ad = ad.strip()
    if ad in ("C", "A"):
        return C_P if bonded_hetero else C_H
    if ad == "N":
        return N_D if has_polar_h else N_P
    if ad in ("NA", "NS"):
        return N_DA if has_polar_h else N_A
    if ad == "O":
        return O_D if has_polar_h else O_P
    if ad in ("OA", "OS"):
        return O_DA if has_polar_h else O_A
    if ad in ("S", "SA"):
        return S_P
    if ad == "P":
        return P_P
    if ad == "F":
        return F_H
    if ad in ("Cl", "CL"):
        return Cl_H
    if ad in ("Br", "BR"):
        return Br_H
    if ad == "I":
        return I_H
    if ad in ("Si", "SI"):
        return Si
    if ad in ("Se", "SE"):
        return S_P        # atom_equivalence_data aliases Se to S in the source
    if ad.upper() in METALS:
        return Met_D
    return None


def parse_pdbqt_atoms(path, models=False):
    """(xyz, ad_type) for heavy atoms, plus the polar hydrogens needed for donor assignment."""
    heavy, hyd, cur_h, cur = [], [], [], []
    def flush():
        return (cur[:], cur_h[:])
    out = []
    with open(path) as f:
        for line in f:
            if line.startswith("MODEL"):
                cur, cur_h = [], []
            elif line.startswith(("ATOM", "HETATM")):
                ad = line[77:79].strip()
                try:
                    p = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                except ValueError:
                    continue
                if ad in ("HD", "HS", "H"):
                    cur_h.append(p)
                else:
                    cur.append((p, ad))
            elif line.startswith("ENDMDL"):
                out.append(flush())
                cur, cur_h = [], []
    if cur:
        out.append(flush())
    return out if models else (out[0] if out else ([], []))


def type_atoms(atoms, polar_h):
    """Assign XS types, resolving polar hydrogens and heteroatom neighbours by distance."""
    xyz = np.asarray([a[0] for a in atoms], dtype=float)
    ads = [a[1] for a in atoms]
    types = []
    if not len(xyz):
        return xyz, types
    ph = np.asarray(polar_h, dtype=float) if len(polar_h) else None
    # lib/atom_constants.h:210 -- a heteroatom is any AutoDock type other than A, C, H and HD,
    # so the halogens count: a carbon bonded to chlorine is C_P and is not hydrophobic. Treating
    # only N/O/S/P as heteroatoms put the two halogenated ligands 0.11 and 0.16 kcal/mol out.
    hetero = np.asarray([i for i, a in enumerate(ads)
                         if a.strip() not in ("A", "C", "H", "HD")], dtype=int)
    for i, ad in enumerate(ads):
        has_h = False
        if ph is not None and ad.strip() in ("N", "NA", "NS", "O", "OA", "OS"):
            has_h = bool(np.any(np.linalg.norm(ph - xyz[i], axis=1) < 1.3))
        bonded_het = False
        if ad.strip() in ("C", "A") and len(hetero):
            d = np.linalg.norm(xyz[hetero] - xyz[i], axis=1)
            bonded_het = bool(np.any(d < 1.9))
        types.append(xs_type(ad, has_h, bonded_het))
    return xyz, types


def inter_score(lig_xyz, lig_types, rec_xyz, rec_types, rec_tree, radius_override=None):
    """Weighted sum of the five intermolecular terms, as the program computes it.

    radius_override maps an XS type to a replacement radius, which is how a differentiated
    sulfur radius is tested; it may also be a callable taking (type, index) for per-atom radii.
    """
    def rad(t, idx=None, ligand=False):
        if radius_override is not None:
            if callable(radius_override):
                r = radius_override(t, idx, ligand)
                if r is not None:
                    return r
            elif t in radius_override:
                return radius_override[t]
        return XS_RADIUS.get(t, 0.0)

    g1 = g2 = rep = hyd = hb = 0.0
    for i in range(len(lig_xyz)):
        t1 = lig_types[i]
        if t1 is None:
            continue
        near = rec_tree.query_ball_point(lig_xyz[i], CUTOFF)
        if not near:
            continue
        r1 = rad(t1, i, True)
        d = np.linalg.norm(rec_xyz[near] - lig_xyz[i], axis=1)
        for k, j in enumerate(near):
            t2 = rec_types[j]
            if t2 is None:
                continue
            r = d[k]
            if r >= CUTOFF:
                continue
            surf = r - (r1 + rad(t2, j, False))
            g1 += math.exp(-((surf / 0.5) ** 2))
            g2 += math.exp(-(((surf - 3.0) / 2.0) ** 2))
            if surf < 0.0:
                rep += surf * surf
            if t1 in HYDROPHOBIC and t2 in HYDROPHOBIC:
                hyd += slope_step(1.5, 0.5, surf)
            if ((t1 in DONOR and t2 in ACCEPTOR) or (t1 in ACCEPTOR and t2 in DONOR)):
                hb += slope_step(0.0, -0.7, surf)
    return (W_GAUSS1 * g1 + W_GAUSS2 * g2 + W_REPULSION * rep
            + W_HYDROPHOBIC * hyd + W_HBOND * hb)


def load_receptor(path_pdbqt):
    from scipy.spatial import cKDTree
    atoms, polar_h = parse_pdbqt_atoms(path_pdbqt)
    xyz, types = type_atoms(atoms, polar_h)
    return xyz, types, cKDTree(xyz)
