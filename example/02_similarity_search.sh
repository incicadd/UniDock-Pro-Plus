#!/bin/bash
# Ligand-based screening: no receptor at all, only a reference ligand.
#
# Each candidate is posed against the reference's shape and chemistry rather than against a
# protein, so this works for a target with no structure. Pass --reference_ligand without
# --receptor and the program reports "Mode: Similarity searching".
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

$UDPP \
  --reference_ligand "$REFERENCE" \
  --ligand_index "$LIGANDS" \
  $BOX \
  --search_mode "$MODE" \
  --dir ./runs/02_similarity_search

echo
echo "poses in ./runs/02_similarity_search, ranked by similarity to the reference"
