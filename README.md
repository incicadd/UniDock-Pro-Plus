# UniDock‑Pro+

UniDock‑Pro+ is an all‑in‑one GPU‑accelerated virtual screening platform. It provides classical
docking, ligand similarity searching, and hybrid docking in a single binary.

> **Project lineage.** UniDock‑Pro+ is a fork of
> [UniDock‑Pro](https://github.com/NiBoyang/UniDock-Pro)
> ([DOI: 10.1021/acs.jcim.5c02587](https://pubs.acs.org/doi/full/10.1021/acs.jcim.5c02587)),
> which in turn is a fork of [Uni‑Dock](https://github.com/dptech-corp/Uni-Dock)
> ([DOI: 10.1021/acs.jctc.2c01145](https://doi.org/10.1021/acs.jctc.2c01145)), which itself is a
> GPU‑accelerated version of AutoDock Vina.

The binary is `udpp`.

---

## What is New and Improved Relative to UniDock‑Pro

### New scoring options

* **`--affinity_model`** — reranks ligands by `total - w * predicted_affinity`, where the
  prediction comes from a network trained on 9,665 crystallographic complexes carrying a binding
  constant measured for that ligand against that protein. No decoy appears anywhere in its
  training data. Computed inside the binary, so no second step and no Python; it costs about 1%
  of run time. Ships as `models/affinity_v1_native.txt`.
* **`--elec_weight`** — post‑docking electrostatic rescoring, computed from the partial charges
  in the input PDBQT files. The Vina hydrogen‑bond term is distance‑only and charge‑blind, so a
  salt bridge and a neutral hydrogen bond score alike; this term distinguishes them.
  `scripts/add_charges_pdbqt.py` writes charges into files that lack them.
* **A directional hydrogen‑bond term** behind the `UDP_HB_WEIGHT` environment variable, off by
  default. Experimental.

### Correctness and performance fixes to the CUDA path

* Uninitialised scratch buffers are cleared, and a missing tile synchronisation in the BFGS warp
  routine is added.
* The pair‑table copy‑back is overlapped, device allocations are pooled, and the tile width is
  selectable.

### Supporting scripts

* `scripts/learned_rescore.py` — a learned pose ranker, worth 116 more near‑native poses of
  1,977 over the program's own choice, closing 23% of the gap to what the search actually
  reaches.
* `scripts/add_charges_pdbqt.py` — writes partial charges into the charge column of a PDBQT
  file, for use with `--elec_weight`.
* `scripts/affinity_rescore.py` — the affinity model applied from outside the program, to poses
  already on disk.

### Measured guidance for the inherited modes

Classical docking, ligand similarity searching and hybrid docking all come from UniDock‑Pro.
What is new is that they have been measured against each other on two independent benchmarks,
so there is now an evidence‑based answer to which one to use.

| mode | DUD-E, 102 targets | DEKOIS 2.0, 78 targets |
|---|---|---|
| classical docking | 0.207 | 0.127 |
| ligand similarity searching | 0.411 | — |
| **hybrid docking** | **0.444** (better on 92, t = 10.7) | **0.268** (better on 57, t = 5.7) |

Mean BEDROC(80.5), an early‑recognition measure. **Hybrid docking is much the strongest mode**,
and it is the only change in this work that kept most of its advantage on a second, independently
constructed benchmark. Note that similarity searching alone reaches 0.411 of hybrid's 0.444, so
most of the gain is the ligand‑based term; use a reference ligand from a different chemical
series than your candidates if you want the docking to carry its own weight.

### One preparation detail that matters more than any scoring change

**Receptors need their polar hydrogens.** A receptor prepared without them has no
hydrogen‑bond donors at all, and every nitrogen and oxygen types as acceptor‑only. In our
testing this single defect cost more accuracy than every scoring improvement here put together:
near‑native pose selection over 1,977 complexes fell from 49.0% to 38.7%. If you prepare
receptors with Open Babel, `-h` is not optional.

### What not to expect

The affinity model gains +0.062 on DUD-E but retains only +0.006 of that on DEKOIS 2.0, and adds
nothing at all on top of hybrid docking (+0.000 at w = 1). Electrostatic rescoring improves pose
selection by 18 complexes of 1,977 and is worth −0.001 on enrichment, i.e. nothing. Both are
documented here with their measured limits rather than their best numbers.

---

## Building from source

1. **Install dependencies**

   * **CUDA Toolkit ≥ 11.8** — follow NVIDIA's [installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).
   * **CMake ≥ 3.16**
   * **C++ compiler** (must be [compatible with NVCC](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy); `g++` works in most cases)
   * **Boost ≥ 1.72**

     ```bash
     sudo apt install \
       libboost-system-dev libboost-thread-dev libboost-serialization-dev \
       libboost-filesystem-dev libboost-program-options-dev libboost-timer-dev
     ```

     If the above does not satisfy version requirements, install from [Boost source](https://www.boost.org/users/download/) or via Anaconda:
     `conda install -c anaconda libboost`.

   * **libarchive** (for `--ligand_archive`): `sudo apt install libarchive-dev` (Debian/Ubuntu) or `sudo dnf install libarchive-devel` (RHEL/Fedora).
     Without root access, point CMake at another copy (e.g. from conda) with `-DLibArchive_INCLUDE_DIR=<dir containing archive.h> -DLibArchive_LIBRARY=<path to libarchive.so>`.
     To build without it, add `-DUDP_WITH_LIBARCHIVE=OFF` to the `cmake -B build` command.

2. **Clone the repository**

   ```bash
   git clone https://github.com/incicadd/UniDock-Pro-Plus.git
   ```

3. **Build with CMake**

   ```bash
   cd UniDock-Pro-Plus
   cmake -B build
   cmake --build build -j4
   ```

   With **CUDA 13 or newer**, add `-DCMAKE_CUDA_STANDARD=17` to the `cmake -B build` command (CUDA 13 requires C++17 for device code).
   To build only for your own GPU, add e.g. `-DCMAKE_CUDA_ARCHITECTURES=120` (RTX 50 series); this shortens compile time.

The main binary `udpp` will be generated under `build/`.

---

## Usage

Run `./udpp --help` for the full set of options, or `--help_advanced` for all of them. Minimal,
reproducible examples are shown below, and `example/` holds eight runnable scripts.

> **Always set `--search_mode`** to one of `fast`, `balance`, or `detail` (exhaustiveness 128 / 384 / 512 with 20 / 40 / 40 search steps).
> For batch inputs, leaving it unset (and not giving `--exhaustiveness`) falls back to `balance`. For single-ligand docking (`--ligand`) there is no fallback: unset gives exhaustiveness 8 with heuristic step counts, which is not a tested configuration.

### Input expectations

* **Receptor:** `.pdbqt`, **with polar hydrogens** (see above).
* **Ligands (batch):** Three batch input methods are supported:
  * A text file (`--ligand_index`) listing `.pdbqt` paths, one per line (paths must not contain spaces)
  * A directory (`--ligand_dir`) containing `.pdbqt` files (not searched recursively)
  * One or more archives (`--ligand_archive`) of `.pdbqt` files: `.tar`, `.tar.gz`/`.tgz`, `.tar.xz`, `.tar.zst`, `.zip`, ... (see below)

  Ligands that fail to parse, or exceed 150 atoms or 48 torsions, are reported and skipped.
  Flexible macrocycles as written by Meeko (by default rings of 7 or more atoms, opened at a `CG0`–`CG0` bond with `G0` dummy atoms) are kept closed during the search by the linear attraction term (`--weight_glue`, default 50), as in AutoDock Vina 1.2.
* **Ligand (single):** `--ligand lig.pdbqt`, optionally with `--out poses.pdbqt` (default: `lig_out.pdbqt` next to the input). Cannot be combined with batch inputs.
* **Reference ligand(s) (for similarity searching or hybrid docking):**
  * Single reference: `--reference_ligand ref.pdbqt`
  * Multiple references (ensemble): `--reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt` (space-separated)
* **Search box:** `--center_{x,y,z}` and `--size_{x,y,z}` in Å
* **Output directory:** `--dir <path>`, required for batch inputs (created if missing). Each ligand's poses are written to `<dir>/<ligand name>_out.pdbqt`.

---

### Classical docking

A single ligand:

```bash
./udpp \
  --receptor rec.pdbqt \
  --ligand lig.pdbqt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --out lig_out.pdbqt
```

Using a ligand index file:

```bash
./udpp \
  --receptor rec.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

Using a ligand directory:

```bash
./udpp \
  --receptor rec.pdbqt \
  --ligand_dir ./ligands/ \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

### Ligand similarity searching

> **Important:** the grid box must contain the reference ligand(s). Only the part of a reference inside the box shapes the similarity map, so a reference that lies outside it leaves the map empty and every `INTER` score 0. The box in the examples below is centred at the origin, which assumes reference ligands whose own coordinates are centred there; for a ligand taken from a crystal structure, either centre the box on it (`--center_x/y/z` at its centroid) or translate it to the origin. udpp stops with the needed `--center_x/y/z` if a reference lies entirely outside the box, and warns if only part of it does.

With a single reference ligand:

```bash
./udpp \
  --reference_ligand ref.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode fast \
  --dir ./results
```

With multiple reference ligands (ensemble):

```bash
./udpp \
  --reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode fast \
  --dir ./results
```

### Hybrid docking

The strongest mode; see the table above.

> **Important:** In **hybrid mode**, the `--reference_ligand` **must be provided in its co‑crystallized pose with the specified receptor**.

With a single reference ligand:

```bash
./udpp \
  --receptor rec.pdbqt \
  --reference_ligand ref.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode detail \
  --dir ./results
```

With multiple reference ligands (ensemble):

```bash
./udpp \
  --receptor rec.pdbqt \
  --reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode detail \
  --dir ./results
```

Each output pose carries `REMARK REFLIG_CONTRIB`, the reference‑ligand part of its score, so the
docking and similarity components can be separated afterwards.

### Screening from a ligand archive

A library of a million PDBQT files is painful for most filesystems. `--ligand_archive` streams
ligands straight out of an archive; nothing is extracted to disk.

```bash
./udpp \
  --receptor rec.pdbqt \
  --ligand_archive ligands.tar.gz \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

* Only regular members ending in `.pdbqt` are used; folders inside the archive are allowed.
* Output names are built from the member path with `/` replaced by `__`, e.g. `set1/lig7.pdbqt` → `results/set1__lig7_out.pdbqt`. With several archives, the archive file name is prefixed as well (`ligands.tar.gz__set1__lig7_out.pdbqt`).
* Several archives can be given (space-separated); `-` reads an archive from stdin, e.g. `zstd -dc lib.tar.zst | ./udpp ... --ligand_archive -`.
* Ligands are processed in archive order, in sets of up to 1,000,000 ligands, so arbitrarily large archives can be screened.
* A corrupt or truncated archive stops the run with an `Archive error:` message. Results for sets of ligands that were already docked remain in `--dir`.

Docking flexible ligands from an archive also outperformed pre‑expanding conformers in our
testing — BEDROC 0.170 against 0.133 for rigid docking of pre‑generated conformers, at an
eighteenth of the storage.

### Reranking with the affinity model

```bash
./udpp \
  --receptor rec.pdbqt \
  --ligand_archive ligands.tar.gz \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --affinity_model models/affinity_v1_native.txt \
  --affinity_weight 1.0 \
  --rank_by affinity \
  --top_n 1000 \
  --dir ./results
```

`--affinity_model` adds `REMARK AFFINITY` and `REMARK TOTAL - W*AFF` to every pose. It only makes
the combined ranking **available**: pass `--rank_by affinity` as well for `--top_n` and
`--cutoff_score` to use it, so the kept set is the N best after rescoring rather than before.
It needs a receptor, so it is unavailable in similarity searching, and it prints a warning in
hybrid mode, where the score it is subtracted from already carries a reference‑ligand term.

The default weight of 1.0 was chosen before benchmarking, because equal weighting needs no
reference to a decoy set. It lies within 0.003 of the measured optimum over 102 DUD-E targets and
is considerably more consistent than the tuned value.

**What to expect.** On DUD-E, mean BEDROC(80.5) rises from 0.207 to 0.269, improving 91 of 102
targets. On the independently built DEKOIS 2.0, with receptors prepared identically, the same
term is worth +0.006 over 78 targets — not distinguishable from zero — and −0.009 over the 16
targets whose proteins it was not trained on. Combined with hybrid docking it adds +0.000.
Treat the DUD-E figure as an upper bound that has not been reproduced elsewhere.

Overhead is about 1% of run time (measured over 21,209 ligands, `--search_mode fast`).

### Electrostatic rescoring

```bash
python scripts/add_charges_pdbqt.py receptor rec.pdbqt     # edits in place

./udpp \
  --receptor rec.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --elec_weight 0.25 \
  --dir ./results
```

Both receptor and ligands need real partial charges; Gasteiger charges from a preparation tool
work, or `scripts/add_charges_pdbqt.py` writes them in. A weight near 0.25 was the best of those
tried. This improves **pose selection** (18 more near‑native poses of 1,977) and does nothing for
enrichment.

### Keeping only the top hits, or hits below a score cutoff

For large screens, `--top_n N` keeps output files only for the N best-scoring ligands (ranked by the mode‑1 `REMARK VINA RESULT` score), e.g. `--top_n 1000`. Works with every batch input (`--ligand_index`, `--ligand_dir`, `--ligand_archive`).

* A ligand's file is written as soon as it enters the current top N, and deleted when better ligands push it out, so the output directory never holds more than N result files.
* At the end of the run, `<dir>/top_n_hits.tsv` lists the kept hits, best first (`rank`, `score`, `file`).
* If a run is interrupted, the directory holds the top N found so far, but `top_n_hits.tsv` is only written when the run completes.

`--cutoff_score X` writes output files only for ligands whose mode‑1 score is below `X`, e.g. `--cutoff_score -9.0`. The score is compared as printed in `REMARK VINA RESULT` (3 decimals), so a ligand printed as `-9.000` is not written with `--cutoff_score -9.0`.

* Unlike `--top_n`, the cutoff does not depend on the other ligands in the run, so a library split over several runs gives the same hits as one run over the whole library.
* With both options, only ligands below the cutoff compete for the top N.
* At the end of the run, udpp prints how many docked ligands scored below the cutoff.

Each pose in an output file has these score lines:

```
REMARK VINA RESULT:    -9.171      0.000      0.000
REMARK INTER + INTRA:    -9.171
REMARK INTER:            -6.005
REMARK INTRA:            -3.166
REMARK INTER PER HEAVY ATOM:    -0.240
```

`INTER` is the interaction with the receptor and/or reference ligands, `INTRA` the ligand's internal energy, and `INTER PER HEAVY ATOM` is `INTER` divided by the number of ligand heavy atoms. The `VINA RESULT` score is `INTER + INTRA` (plus the reference ligand contribution in hybrid mode). In similarity searching, larger flexible ligands can gain a large favourable `INTRA` term by folding onto themselves (e.g. intramolecular stacking of aromatic rings), which then dominates the ranking. `--rank_by inter` or `--rank_by inter_per_heavy_atom` makes `--cutoff_score` and `--top_n` use the mode‑1 `INTER` or `INTER PER HEAVY ATOM` value instead of the `VINA RESULT` score (`--rank_by total`, the default), e.g. `--rank_by inter --cutoff_score -7.0`. The poses within each file are still ordered by the `VINA RESULT` score, and `top_n_hits.tsv` names the score it ranked by in its header.

#### Self-docking of the reference ligand(s)

With `--reference_ligand`, each reference ligand is docked against the map built from the reference ligand(s) before the library ligands are read, and reported on stdout:

```
Self-docking of the reference ligand(s):

aa2ar_xtal_lig.pdbqt
REMARK VINA RESULT:   -27.342      0.000      0.000
REMARK INTER + INTRA:   -27.342
REMARK INTER:           -27.026
REMARK INTRA:            -0.315
REMARK INTER PER HEAVY ATOM:    -1.126
```

One such block is written per reference ligand, giving the score a ligand reaches against its own map as a reference point for the hit scores. Ligands prepared with Meeko also carry a `REMARK SMILES` line, which is copied through to the output and is what `scripts/udp_results_to_sdf.py` uses to restore bond orders. No pose files are written for these runs, the output directory holds only the library ligands, and the self-docked references take part in neither `--cutoff_score` nor `--top_n`. With several references the map is the combination of all of them, so each one scores lower than it would on its own.

Each output file holds up to `--num_modes` binding modes (default 9), best first; the second and third `REMARK VINA RESULT` columns are RMSDs from mode 1. With several `--reference_ligand` files, the references are combined into one similarity map, so each ligand is still docked once and gets one set of modes. `--pick_highest_score` writes only mode 1 to each file. Unlike `--num_modes 1`, it does not change the search, so mode 1 and its score are the same as without the option.

### Combining results into one SDF

`scripts/udp_results_to_sdf.py` writes the mode‑1 pose of every `*_out.pdbqt` file in one or more output directories to a single SDF, sorted by score (best first). The PDBQT files are only read. It needs RDKit and Meeko, and ligands prepared with Meeko (their `REMARK SMILES` lines are used to restore bond orders and hydrogens).

```bash
python scripts/udp_results_to_sdf.py ./results_chunk01 ./results_chunk02 -o hits.sdf
```

Each record is named by `STRUCTURE_ID` (the file name without `_out.pdbqt`) and has the properties `STRUCTURE_ID`, `SMILES`, `UNIDOCK_SCORE` (mode‑1 `VINA RESULT` score), `INTER`, `INTRA`, `INTER_PER_HEAVY_ATOM` (mode‑1 values of the `REMARK` lines described above), `MW` (average molecular weight) and `NUM_ROT_BONDS` (RDKit rotatable bonds). Every other `REMARK <NAME>: <value>` line in the ligand's PDBQT file, such as a `REMARK ID:   XYZ123` line added at ligand preparation (udpp copies the input `REMARK` lines into its output), becomes one more property `<NAME>`; udpp's own score lines, Meeko's `REMARK Flexibility Score:` and names that clash with the properties above are skipped. Records are sorted by `UNIDOCK_SCORE`, or by `INTER` or `INTER_PER_HEAVY_ATOM` with `--sort_by inter` or `--sort_by inter_per_heavy_atom` (the names of udpp's `--rank_by`). If a `STRUCTURE_ID` occurs in several directories, only its best record by that score is kept. Files that cannot be converted are reported and skipped. `--smiles kekule` writes the `SMILES` property in Kekulé form (explicit single/double bonds) instead of the aromatic SMILES from the PDBQT files (`--smiles aromatic`, the default). `-j N` sets the number of worker processes (default: all CPUs).

### Progress and resuming

`--progress_line N` prints a progress line every N docked ligands (default 0: no progress lines), e.g. with `--progress_line 20000`:
`Progress:  20000 ligands docked; set 1 (input ligands 1-1000000):  20000 of 999847 docked in      6m41s`.
The counts are right-aligned to the width of the set size, and the time is the wall time since the start of the run. A line is also printed when each set is finished. Ligands are read in sets of up to 1,000,000 and docked grouped by size within each set, so the line names the input range of the set being docked rather than an exact input position.

`--skip_ligands N` skips the first N input ligands, e.g. to resume an interrupted run. Inputs are numbered in the order `--ligand_index`, `--ligand_dir`, `--ligand_archive` (archives in the order given), the same numbering as in the progress line. To resume after a crash, skip the ligands of all sets that were finished: if the last completed set covered input ligands 1000001-2000000, use `--skip_ligands 2000000`.

* Skipped archive members are not parsed, but the archive is still decompressed up to that point, which takes a few seconds per million ligands for a `.tar.gz`.
* Use a new `--dir` when resuming with `--top_n`, since the new run does not know about the files of the earlier run (see above).

### Performance and GPU memory

* udpp docks ligands in batches sized to fill the GPU: by default each batch uses up to 95% of the GPU memory that is free when the run starts.
* `--max_gpu_memory <MiB>` caps the memory used for batches, e.g. `--max_gpu_memory 8000` to leave room for other GPU jobs. Values above the free memory are capped with a warning. udpp prints `Using up to N MiB of GPU memory for docking batches` at the start of a run.
* For the best throughput, run **one udpp process per GPU** with all GPU memory. Running several udpp processes on the same GPU is slower, because batches get smaller and each process repeats the setup work.
* CPU-side work (ligand parsing and setup, pose refinement and rescoring) uses all CPU cores via OpenMP. Use `OMP_NUM_THREADS=<n>` to limit the number of threads.

---

## Worked examples

`example/` holds eight runnable scripts against an included receptor and eight ligands, one per
capability, each stating what it is worth on the benchmarks. Run any of them from that directory:

```bash
cd example
./03_hybrid_mode.sh          # the strongest mode
```

| script | shows |
|---|---|
| `01_pure_docking.sh` | classical docking, the baseline |
| `02_similarity_search.sh` | reference ligand only, no receptor |
| `03_hybrid_mode.sh` | receptor and reference ligand together |
| `04_top_hits.sh` | `--top_n`, flat disk use on large screens |
| `05_affinity_rescoring.sh` | `--affinity_model` and `--rank_by affinity` |
| `06_electrostatics.sh` | `--elec_weight` with charges written in |
| `07_ligand_archive.sh` | screening straight out of a `.tar.gz` |
| `08_results_to_sdf.sh` | collecting the poses into one SDF |

See `example/README.md` for what each one measured.

---

## Acknowledgements

UniDock‑Pro+ builds on the ideas and engineering of **AutoDock Vina** and the GPU‑accelerated
**Uni‑Dock** and **UniDock‑Pro** projects. We thank their authors and contributors for
foundational work that enabled this fork.

## Citation

If you use UniDock‑Pro+ in academic work, please cite the papers of the projects it builds on:

* **UniDock‑Pro:** [10.1021/acs.jcim.5c02587](https://pubs.acs.org/doi/full/10.1021/acs.jcim.5c02587)
* **Uni‑Dock:** [10.1021/acs.jctc.2c01145](https://doi.org/10.1021/acs.jctc.2c01145)
* **AutoDock Vina 1.2.0:** [10.1021/acs.jcim.1c00203](https://doi.org/10.1021/acs.jcim.1c00203)
* **AutoDock Vina:** [10.1002/jcc.21334](https://doi.org/10.1002/jcc.21334)

## License

Apache License 2.0; see `LICENSE`. UniDock‑Pro+ is a modified version of UniDock‑Pro, which
derives from Uni‑Dock and AutoDock Vina, both Apache‑2.0. `NOTICE` records the upstream
copyright holders and lists the modifications, as section 4(b) of the license requires.

## Support and contributing

Bug reports and feature requests go to the
[issue tracker](https://github.com/incicadd/UniDock-Pro-Plus/issues). When reporting a problem,
please include:

* the exact error message
* your version of the program (`udpp --version`)
* the type of computer system you are running it on
* all command line options, and the configuration file if one was used
* the receptor, ligand and flexible side chain PDBQT files
* the random seed, which the program prints when it starts

Pull requests are not currently accepted. Bug reports and suggestions through the issue tracker
are welcome.

## Contact

mn1 — mn1@actyondiscovery.com

---

Developed at Actyon Discovery, Inc.
