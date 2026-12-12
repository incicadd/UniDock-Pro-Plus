#!/bin/bash
# Classical docking: score each ligand against the receptor alone.
#
# This is what Uni-Dock and AutoDock Vina do, and the baseline every other example here is
# measured against. On the DUD-E benchmark it reaches BEDROC(80.5) = 0.207 averaged over 102
# targets, which the hybrid mode of example 03 roughly doubles.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

$UDPP \
  --receptor "$RECEPTOR" \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --dir ./runs/01_pure_docking

echo
echo "poses in ./runs/01_pure_docking; each carries REMARK VINA RESULT with its score"
