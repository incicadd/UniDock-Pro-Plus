# Shared settings for the worked examples. Sourced, not run.
#
# The box is the one the reference ligand occupies in this receptor; for a target of your own,
# take the centre from a co-crystallised ligand or from a pocket-detection run.
UDPP="${UDPP:-../build/udpp}"
BOX="--center_x 32.790 --center_y 38.342 --center_z 58.486 --size_x 28 --size_y 28 --size_z 28"
RECEPTOR="./receptor/rec.pdbqt"
REFERENCE="./ref_lig/xtal_lig.pdbqt"
LIGANDS="ligand_index.txt"
MODE="${MODE:-balance}"

if [ ! -x "$UDPP" ]; then
    echo "udpp not found at $UDPP -- build it first, or set UDPP=/path/to/udpp" >&2
    exit 1
fi
