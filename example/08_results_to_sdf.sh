#!/bin/bash
# Collecting the poses into one SDF for viewing or further work.
#
# The docking writes one pdbqt per ligand, which most cheminformatics tools would rather receive
# as a single SDF with bond orders restored.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

if ! python3 -c "import meeko, rdkit" 2>/dev/null; then
    echo "this example needs meeko and rdkit:" >&2
    echo "    pip install meeko rdkit" >&2
    exit 1
fi

RUN="${RUN:-./runs/03_hybrid_mode}"
if [ ! -d "$RUN" ]; then
    echo "run 03_hybrid_mode.sh first, or set RUN to another results directory" >&2
    exit 1
fi

python3 ../scripts/udp_results_to_sdf.py "$RUN" -o ./runs/hits.sdf
echo
echo "wrote ./runs/hits.sdf"
