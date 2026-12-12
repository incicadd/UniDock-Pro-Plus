# Worked examples

Eight runnable scripts, each one capability, in rough order of how much they change the result.
Run any of them from this directory; they share `common.sh` for the box and input paths and
write into `runs/`.

```bash
./01_pure_docking.sh          # classical docking, the baseline
./03_hybrid_mode.sh           # docking + reference ligand -- the largest improvement
```

Set `MODE=fast` for a quick pass or `MODE=detail` for a careful one; the default is `balance`.
Set `UDPP=/path/to/udpp` if the binary is not at `../build/udpp`.

| script | what it shows | measured effect |
|---|---|---|
| `01_pure_docking.sh` | receptor only, as Uni-Dock and Vina do it | BEDROC 0.207 on DUD-E, the baseline |
| `02_similarity_search.sh` | reference ligand only, no receptor needed | BEDROC 0.411 |
| `03_hybrid_mode.sh` | receptor and reference ligand together | BEDROC 0.444, replicates on DEKOIS |
| `04_top_hits.sh` | keep only the best N, flat disk use | none; a throughput feature |
| `05_affinity_rescoring.sh` | rerank by a model trained on measured Kd | 0.207 to 0.269 on pure docking |
| `06_electrostatics.sh` | Coulomb term from pdbqt partial charges | +18 near-native poses of 1,977 |
| `07_ligand_archive.sh` | screen straight out of a .tar.gz | none; a throughput feature |
| `08_results_to_sdf.sh` | collect the poses into one SDF | post-processing |

## What the numbers mean

BEDROC(80.5) averaged over the 102 DUD-E targets, which is an early-recognition measure: it
asks how many actives appear at the very top of the ranking rather than how good the ranking is
overall. The baseline of 0.207 is this program's classical docking on those targets.

Two of these were validated against a second, independent benchmark. Hybrid mode kept 60% of
its gain on DEKOIS 2.0 (0.127 to 0.268 over 78 targets, paired t = 5.73). The affinity model
kept 10% (+0.006, not significant), and adds nothing on top of hybrid mode. Where a number
below is from DUD-E alone, treat it as an upper bound.

## Input expectations

Receptor and ligands as PDBQT. The receptor needs its **polar hydrogens**: a receptor prepared
without them has no hydrogen-bond donors at all, and every nitrogen and oxygen types as
acceptor-only. In our own testing that one defect cost more accuracy than every scoring change
in the program put together -- near-native pose selection fell from 49.0% to 38.7%. If you
prepare receptors with Open Babel, `-h` is not optional.

Charges matter only for `06_electrostatics.sh`; the other examples ignore the charge column.

## The example target

A receptor, its co-crystallised ligand as the reference, and eight decoys. Small enough to run
in seconds and large enough to show the output formats. It is not a benchmark -- eight ligands
cannot measure enrichment -- so the numbers in the table above come from the full DUD-E and
DEKOIS runs, not from this directory.
