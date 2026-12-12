#!/bin/bash
# Keeping only the best hits, for screens too large to write every pose.
#
# --top_n keeps output files for the N best ligands and discards the rest as it goes, so disk
# use stays flat however many ligands are screened. A ranking of the kept hits is written to
# top_n_hits.tsv. --cutoff_score does the same by score rather than by count.
#
# --rank_by chooses which score decides: total (the default), inter, inter_per_heavy_atom, or
# affinity when a model is loaded as in example 05.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

$UDPP \
  --receptor "$RECEPTOR" \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --top_n 3 \
  --dir ./runs/04_top_hits

echo
cat ./runs/04_top_hits/top_n_hits.tsv
