#!/bin/bash
# Post-docking electrostatic rescoring, for sites where a charge pair does the binding.
#
# The Vina hydrogen-bond term is distance-only and charge-blind: a lysine-carboxylate salt
# bridge scores the same as a neutral hydrogen bond. --elec_weight adds a Coulomb term computed
# from the partial charges in the input pdbqt files, which has to be done after docking because
# the charges are not on the GPU grids.
#
# Both files need real charges first. Gasteiger charges from a preparation tool work, or
# scripts/add_charges_pdbqt.py writes them in. That script edits the file in place, so this
# example works on a copy and leaves the example receptor alone.
#
# What to expect: with force-field charges and a weight near 0.25 this recovered 18 more
# near-native poses out of 1,977 complexes. It is a pose-selection improvement, not a screening
# one -- on enrichment it was worth -0.001 BEDROC, i.e. nothing.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

mkdir -p ./runs/06_electrostatics
CHARGED=./runs/06_electrostatics/rec_charged.pdbqt
cp "$RECEPTOR" "$CHARGED"

echo "charging the receptor copy ..."
python3 ../scripts/add_charges_pdbqt.py receptor "$CHARGED"

$UDPP \
  --receptor "$CHARGED" \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --elec_weight 0.25 \
  --dir ./runs/06_electrostatics

echo
echo "poses in ./runs/06_electrostatics, rescored with electrostatics at w = 0.25"
