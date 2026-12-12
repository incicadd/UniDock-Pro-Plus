#!/bin/bash
# Screening from an archive, for libraries too large to hold as loose files.
#
# A million pdbqt files is painful for most filesystems and slow to read. --ligand_archive takes
# a .tar, .tar.gz or .zip and streams the ligands out of it, which keeps the library as one file
# and avoids a directory of millions of entries. Several archives can be given at once.
#
# Flexible docking from an archive also beat pre-expanding conformers in our testing: docking
# the flexible ligands reached BEDROC 0.170 against 0.133 for rigid docking of pre-generated
# conformers, at a eighteenth of the storage.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

if [ ! -f ./ligands.tar.gz ]; then
    echo "packing the example ligands into an archive ..."
    tar -czf ./ligands.tar.gz -C ./ligands .
fi

$UDPP \
  --receptor "$RECEPTOR" \
  --ligand_archive ./ligands.tar.gz \
  $BOX \
  --search_mode "$MODE" \
  --top_n 3 \
  --dir ./runs/07_ligand_archive

echo
cat ./runs/07_ligand_archive/top_n_hits.tsv
