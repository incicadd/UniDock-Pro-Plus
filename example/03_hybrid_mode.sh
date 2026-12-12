#!/bin/bash
# Hybrid mode: receptor and reference ligand together. The best-performing mode in this program.
#
# A pose is scored both against the protein and against the reference ligand, and the two are
# summed. Across the 102 DUD-E targets this lifts BEDROC(80.5) from 0.207 to 0.444, better on 92
# of 102, and the gain replicates on DEKOIS 2.0 (0.127 to 0.268 over 78 targets). It is the one
# change in this program that survived an independent benchmark.
#
# Each output pose carries REMARK REFLIG_CONTRIB, the reference-ligand part of its score, so the
# docking and similarity components can be separated afterwards.
#
# Worth knowing: similarity alone reaches 0.411 of the 0.444, so most of the gain is the
# ligand-based term. Use a reference from a different chemical series than your candidates if
# you want the docking to carry its own weight.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

$UDPP \
  --receptor "$RECEPTOR" \
  --reference_ligand "$REFERENCE" \
  --reference_ligand_scale 1.0 \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --dir ./runs/03_hybrid_mode

echo
echo "poses in ./runs/03_hybrid_mode"
grep -h 'REMARK REFLIG_CONTRIB' ./runs/03_hybrid_mode/*_out.pdbqt | head -3
