# UniDock‑Pro

**UniDock‑Pro** is an all‑in‑one **GPU‑accelerated** virtual screening platform. It provides **classical docking**, **ligand similarity searching**, and **hybrid docking** in a single binary.

> **Project lineage.** UniDock‑Pro is a fork of **[Uni‑Dock](https://github.com/dptech-corp/Uni-Dock/)**, which is a GPU-accelerated version of **[AutoDock-Vina](https://github.com/ccsb-scripps/AutoDock-Vina)**. Please also see the Uni‑Dock publication: **DOI: 10.1021/acs.jctc.2c01145**.

## Citation & Preprint

If you use UniDock‑Pro in academic work, please cite the Uni‑Dock paper above and our JCIM paper:

* **UniDock‑Pro:** https://pubs.acs.org/doi/full/10.1021/acs.jcim.5c02587

---

## Building from source

1. **Install dependencies**

   * **CUDA Toolkit ≥ 11.8** — follow NVIDIA’s [installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).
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
     To build without it, add `-DUDP_WITH_LIBARCHIVE=OFF` to the `cmake -B build` command.

2. **Clone the repository**

   ```bash
   git clone https://github.com/NiBoyang/UniDock-Pro.git
   ```

3. **Build with CMake**

   ```bash
   cd UniDock-Pro
   cmake -B build
   cmake --build build -j4
   ```

The main binary `udp` will be generated under `build/`.

---

## Usage

Run `./udp --help` for the full set of options. Minimal, reproducible examples are shown below.

> **Required option — `--search_mode`.**
> You **must** explicitly set `--search_mode` to one of `fast`, `balance`, or `detail`. Leaving it unset is currently **unsupported** and may lead to **incorrect or unstable behavior**.

### Input expectations

* **Receptor:** `.pdbqt`
* **Ligands:** Three input methods are supported:
  * A text file (`--ligand_index`) listing `.pdbqt` paths, one per line
  * A directory (`--ligand_dir`) containing `.pdbqt` files
  * One or more archives (`--ligand_archive`) of `.pdbqt` files: `.tar`, `.tar.gz`/`.tgz`, `.tar.xz`, `.tar.zst`, `.zip`, ... (see below)
* **Reference ligand(s) (for similarity searching or hybrid docking):**
  * Single reference: `--reference_ligand ref.pdbqt`
  * Multiple references (ensemble): `--reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt` (space-separated)
* **Search box:** `--center_{x,y,z}` and `--size_{x,y,z}` in Å
* **Output directory (optional):** `--dir <path>`

### Classical docking

Using a ligand index file:

```bash
./udp \
  --receptor rec.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

Using a ligand directory:

```bash
./udp \
  --receptor rec.pdbqt \
  --ligand_dir ./ligands/ \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

Using a ligand archive (read directly, nothing is extracted to disk):

```bash
./udp \
  --receptor rec.pdbqt \
  --ligand_archive ligands.tar.gz \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode balance \
  --dir ./results
```

Notes on `--ligand_archive`:

* Only regular members ending in `.pdbqt` are used; folders inside the archive are allowed.
* Output names are built from the member path with `/` replaced by `__`, e.g. `set1/lig7.pdbqt` → `results/set1__lig7_out.pdbqt`. With several archives, the archive file name is prefixed as well (`ligands.tar.gz__set1__lig7_out.pdbqt`).
* Several archives can be given (space-separated); `-` reads an archive from stdin, e.g. `zstd -dc lib.tar.zst | ./udp ... --ligand_archive -`.
* Ligands are processed in archive order, in sets of up to 1,000,000 ligands, so arbitrarily large archives can be screened.
* A corrupt or truncated archive stops the run with an `Archive error:` message. Results for sets of ligands that were already docked remain in `--dir`.

### Keeping only the top hits

For large screens, `--top_n N` keeps output files only for the N best-scoring ligands (ranked by the mode‑1 `REMARK VINA RESULT` score), e.g. `--top_n 1000`. Works with every batch input (`--ligand_index`, `--ligand_dir`, `--ligand_archive`).

* A ligand's file is written as soon as it enters the current top N, and deleted when better ligands push it out, so the output directory never holds more than N result files.
* At the end of the run, `<dir>/top_n_hits.tsv` lists the kept hits, best first (`rank`, `score`, `file`).
* If a run is interrupted, the directory holds the top N found so far, but `top_n_hits.tsv` is only written when the run completes.

### Ligand similarity searching

With a single reference ligand:

```bash
./udp \
  --reference_ligand ref.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode fast \
  --dir ./results
```

With multiple reference ligands (ensemble):

```bash
./udp \
  --reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode fast \
  --dir ./results
```

### Hybrid docking

> **Important:** In **hybrid mode**, the `--reference_ligand` **must be provided in its co‑crystallized pose with the specified receptor**.

With a single reference ligand:

```bash
./udp \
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
./udp \
  --receptor rec.pdbqt \
  --reference_ligand ref1.pdbqt ref2.pdbqt ref3.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 0 --center_y 0 --center_z 0 \
  --size_x 20 --size_y 20 --size_z 20 \
  --search_mode detail \
  --dir ./results
```

### Worked example (from the `example/` folder)

From the repository’s `example/` directory:

```bash
  ../build/udp \
  --receptor ./receptor/rec.pdbqt \
  --reference_ligand ./ref_lig/xtal_lig.pdbqt \
  --ligand_index ligand_index.txt \
  --center_x 32.790 --center_y 38.342 --center_z 58.486 \
  --size_x 28 --size_y 28 --size_z 28 \
  --search_mode balance \
  --dir ./results
```

---

## Acknowledgements

UniDock‑Pro builds on the ideas and engineering of **AutoDock Vina** and the GPU‑accelerated **Uni‑Dock** project. We thank their authors and contributors for foundational work that enabled this fork.
