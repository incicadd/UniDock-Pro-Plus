#!/bin/bash
# Reranking by a model trained on measured binding constants.
#
# The model ships as models/affinity_v1_native.txt and was trained on 9,665 crystal complexes
# with a measured Kd, Ki or IC50. It predicts an affinity from the pose's contacts, and the
# ranking score becomes
#
#     total - w * predicted_affinity          (w set by --affinity_weight, default 1.0)
#
# Note that --affinity_model only makes the ranking available: pass --rank_by affinity as well
# to actually rank by it. Without that the model still annotates each pose with REMARK AFFINITY
# but the ranking stays on the docking score.
#
# What to expect. On the 102 DUD-E targets this raised BEDROC(80.5) from 0.207 to 0.269. On the
# independent DEKOIS 2.0 set it retained only +0.006 of that, and combined with the hybrid mode
# of example 03 it adds nothing at all (+0.000 at w = 1). So it helps pure docking modestly and
# is not worth stacking on hybrid mode.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

$UDPP \
  --receptor "$RECEPTOR" \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --affinity_model ../models/affinity_v1_native.txt \
  --affinity_weight 1.0 \
  --rank_by affinity \
  --top_n 3 \
  --dir ./runs/05_affinity_rescoring

echo
cat ./runs/05_affinity_rescoring/top_n_hits.tsv
echo
grep -hE 'REMARK (AFFINITY|TOTAL - W)' ./runs/05_affinity_rescoring/*_out.pdbqt | head -4
