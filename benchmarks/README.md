# solwa benchmark suite

Reproducible measurements of **time, memory, FLOPs and time per step** for

* the **full solve** of any structure you plug in as a Python file (`--suite solve`), and
* the **eigendecomposition in isolation**, on the real layer matrices of that structure
  and on random matrices of the same size (`--suite eig`).

Every case runs in its own fresh Python process, so one case cannot warm up, fragment
or crash the next one, and the thread settings are fixed before torch starts.

```
benchmarks/
  bench.py                  run benchmarks (the only script you need)
  report.py                 rebuild summary.md / CSVs from a result folder
  compare.py                compare two result folders case by case
  measure.py                timers, FLOP counter, memory, environment (internal)
  structures/example_cell.py   example structure = template for your own
```

---

## 1. Five-minute start

```bash
cd ~/PycharmProjects/solwa            # or a worktree of the branch you want to measure
pip install -e .                      # bench.py measures the solwa that `import solwa` finds
python benchmarks/bench.py --device cpu --orders 2 --batch 2 --repeats 2 --out bench-results/smoke
cat bench-results/smoke/summary.md
```

That runs the example structure on the CPU in about 30 s. If it works, continue with
your own structure (section 3) and a real run (section 4).

`--device` is required on purpose: the suite never picks a device by itself.

---

## 2. What is measured, and how

Each `solve` case does four separate passes, so that measuring one thing never
distorts another:

| pass | what it gives | instrumentation |
|---|---|---|
| warm-up (`--warmup`, default 2) | `cold` time of the very first run | none |
| timed runs (`--repeats`, default 5) | **time** (median, min, max, IQR), **peak memory** | none; device synced only at start and end |
| step pass (`--step-repeats`, default 3) | **time per step** | device synced at every step boundary |
| count pass (1 run) | **FLOPs** and **host syncs**, per step | operator counter, not timed |
| profiler pass (only with `--profile`) | torch.profiler trace + kernel table | profiler |

### Time
* `ms/λ` = median wall time of a full run divided by the number of wavelengths.
  A run = build all layers (incl. permittivity setup, Fourier convolution, eigenmodes,
  layer S-matrices) + global S-matrix + objective (+ backward with `--grad on`).
* `spread` = interquartile range / median. Above ~5 % the machine was busy or the
  clocks were moving; repeat the run (section 6).
* Every run starts from scratch (new `solwa.rcwa` object). Nothing is cached between runs.

### Memory
* `dev peak MiB` (CUDA): `torch.cuda.max_memory_allocated` during one run minus what was
  allocated before it, i.e. the extra memory the run needs. `device_reserved_mib` in
  the JSON adds the caching allocator's reserve.
* `host Δ MiB`: peak resident memory (RSS) of the case process minus its RSS before the
  first run. This is the number that matters on CPU, and for `--offload cpu`
  (pinned host memory) on GPU.

### FLOPs
Counted per operator call while the structure runs; only dense linear algebra:

| kind | operators | exactness |
|---|---|---|
| `gemm` | `mm`, `bmm`, `addmm`, `baddbmm` | exact: 2mnk real FLOPs, ×4 for complex |
| `lu` | `linalg.inv`, `linalg.solve`, LU factor/solve | textbook count (inv 2n³, solve ⅔n³ + 2n²k), ×4 complex |
| `eig_est` | `linalg.eig` | **estimate**: 25 n³ ×4 complex. The true count depends on the QR iterations and is unknowable from outside. |

Elementwise work (exp, sqrt, FFT of the permittivity grid) is not counted.
`TFLOP/s` = counted FLOPs / median time. For the eigensolver, trust the eig suite's
**"eig in GEMMs"** (measured time of one eig / measured time of one GEMM of the same
matrices) more than any FLOP number.

### Host syncs
`syncs` counts operations that make the CPU wait for the GPU: `.item()`, `bool(tensor)`
(e.g. `if torch.any(...)`) and the error checks of `linalg.inv`/`solve`. On CPU they cost
nothing, but the count is the same as on CUDA, so you can track them anywhere.

### Time per step
The step pass wraps solwa's internal methods (nothing in solwa is changed):

| step | solwa code | notes |
|---|---|---|
| `build` | structure's `build()` | exclusive part = your own setup code (materials, geometry) |
| `add_layer` | `rcwa.add_layer` | one per layer, contains the steps below |
| `fourier_conv`, `fourier_conv_li` | `_material_conv`, `_material_conv_li` | FFT + Toeplitz, Li inverse rule |
| `modes` | `_eigen_decomposition` | P, Q, PQ product (patterned layer) |
| `eig` | `torch.linalg.eig` | inside `modes` |
| `modes_homogeneous` | `_eigen_decomposition_homogenous` | analytic modes |
| `layer_smatrix` | `_solve_layer_smatrix` | H modes, coupling, layer S-matrix |
| `offload` | `_offload_layer_data` | only with `--offload` |
| `kvectors` | `_kvectors` | wave vectors, in/out media |
| `redheffer` | `solve_global_smatrix` | star products of all layers |
| `objective`, `s_parameters` | objective / `S_parameters` | |
| `backward` | `loss.backward()` | contains `eig_backward` |
| `eig_backward` | `Eig.backward` | |

Steps nest, so `summary.md` lists **inclusive** time (with nested steps) and **exclusive**
time (without). The exclusive column adds up to the whole run. A second table splits
`add_layer`, `modes`, `eig` and `layer_smatrix` per layer index.

Caveat: the step pass syncs the GPU at each boundary, which removes overlap between
steps. Its total is printed next to the bare time; a large gap means the bare run
overlaps work (or the step pass adds overhead). For kernel-level truth use `--profile`
and open the trace (section 5).

### Isolated eig (`--suite eig`)
Per case and matrix set: `torch.linalg.eig`, one GEMM `A @ A`, `linalg.inv(A)` on the
same matrices, and with `--grad on` also eig forward + backward through solwa's `Eig`.

* `--eig-source structure`: the exact matrices solwa hands to the eigensolver for your
  structure (one set per patterned layer, one matrix per wavelength). Layer S-matrices
  are skipped while collecting them, so this costs little memory.
* `--eig-source random`: complex Gaussian matrices of the same size n = 2(2ox+1)(2oy+1).
  Random spectra differ from RCWA spectra; compare both.
* `auto` precision runs the eig in complex128, so it is merged into the c128 eig case.

---

## 3. Plug in your own structure

A structure file is a plain Python module. Copy the template and edit it:

```bash
mkdir -p benchmarks/structures/private        # git-ignored, or use any folder outside the repo
cp benchmarks/structures/example_cell.py benchmarks/structures/private/my_cell.py
```

Required and optional names:

```python
NAME = "my-cell"                 # optional label in the results (default: file name)
PERIOD = (450.0, 450.0)          # required: (Lx, Ly), same unit as the wavelengths
LAM0 = 550.0                     # optional: default first wavelength (else 600)

def parameters(dtype, device):   # optional; needed for --grad on
    return {"radius": torch.tensor(120.0, dtype=dtype, device=device)}

def build(sim, wavelengths, params):   # required
    lam = wavelengths            # tensor; 1-D [B] in batched mode, 0-D in loop mode
    geo = solwa.geometry(*PERIOD, 256, 256, dtype=lam.dtype, device=lam.device)
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=...)
    sim.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
    sim.add_layer(thickness=..., eps=...)    # as many as you like
    # do NOT call sim.solve_global_smatrix(); bench.py does it

def objective(sim):              # optional: scalar for --grad (default: R0 + T0, xx)
    ...
```

Rules for `build`:

1. **Wavelengths come as a tensor.** In the default batched mode it has shape `[B]`, so
   dispersive permittivities must have shape `[B]` (homogeneous) or `[B, nx, ny]`
   (patterned); `x[..., None, None]` turns `[B]` into something that broadcasts against
   a `[nx, ny]` pattern and also works for the 0-D tensor of `--mode loop`.
   `solwa.materials.Material` handles only scalar wavelengths; for batched runs
   interpolate the n/k table yourself (see `eps_asi` in the example).
2. **Take device and dtype from `wavelengths`** (`lam.device`, `lam.dtype`), never from
   `torch.cuda.is_available()`. Pass `device=` to `solwa.geometry` explicitly.
3. **Use `params`** for whatever the gradient should flow into (radius, heights,
   permittivity pixels). They arrive as fresh leaf tensors with `requires_grad=True`
   when `--grad on` is set.
4. `sim` is created by bench.py with period, order, precision and options of the case;
   extra constructor options come from `--rcwa-kwargs` (section 7).
5. Mind the vacuum Rayleigh anomaly: solwa raises an error when λ = period/m at normal
   incidence. Choose `--lam0`/`--dlam` so no wavelength hits it.

Check a new structure before a long run:

```bash
python benchmarks/bench.py --device cpu --structure benchmarks/structures/private/my_cell.py \
    --orders 1,2 --batch 2 --grad off,on --repeats 1 --warmup 1 --step-repeats 1 --out bench-results/check
```

The header prints how many layers (and patterned layers) were found. The last column
of the solve table in `summary.md` is the objective value of each case: it must not
change between runs on the same code, and it should agree between precisions to
roughly their accuracy.

**Privacy:** the results contain the structure's `NAME`, its layer counts and the SHA-256
of the file, plus the objective value and timings. They contain no geometry,
thickness or material data. The structure file itself is never copied. Keep internal
designs outside the repository or in `benchmarks/structures/private/` (git-ignored);
`bench-results/` is git-ignored too.

---

## 4. Running real benchmarks

### Options

| option | default | meaning |
|---|---|---|
| `--device` | required | `cpu`, `cuda`, `cuda:1` |
| `--structure` | example | path to the structure file |
| `--suite` | `solve,eig` | which suites |
| `--orders` | `3,5,7` | Fourier orders, `7` = 7x7, `9x0` = 1-D |
| `--batch` | `8` | wavelengths per case |
| `--precision` | `c128` | `c64`, `c128`, `auto` (`auto_precision=True`) |
| `--offload` | `none` | `none` or `cpu` (`offload_device`) |
| `--grad` | `off` | `off`, `on` (adds backward) |
| `--mode` | `batched` | `batched` (one sim, B wavelengths), `loop` (B sims one after another) |
| `--eig-source` | `structure,random` | matrices for the eig suite |
| `--lam0`, `--dlam` | `LAM0`/600, 1.0 | wavelengths `lam0 + dlam * k` |
| `--repeats`, `--warmup`, `--step-repeats` | 5, 2, 3 | runs per pass |
| `--profile` | off | write a torch.profiler trace per solve case |
| `--threads` | unset | sets `OMP/MKL/OPENBLAS_NUM_THREADS` for the cases |
| `--cpu-list` | unset | pin the cases to CPUs, e.g. `0-3` |
| `--rcwa-kwargs`, `--layer-kwargs` | `{}` | JSON, extra arguments for `rcwa(...)` / `add_layer(...)` |
| `--max-est-gib` | unset | skip cases whose memory estimate is larger |
| `--timeout` | 3600 | seconds per case |
| `--out`, `--tag` | `bench-results/<time>` | result folder, free label |
| `--dry-run` | | list the cases with memory estimates, run nothing |

Comma-separated values span a grid: `--orders 5,7 --precision c64,c128 --grad off,on`
gives 8 solve cases plus the eig cases.

### Always do a dry run first

```bash
python benchmarks/bench.py --device cuda --structure my_cell.py --orders 5,9,13,17 \
    --batch 8 --precision c128,auto --grad off,on --dry-run
```

Each case gets a rough peak-memory estimate (VRAM model fitted on solwa 0.3, good to
maybe ±50 %) and a warning when it exceeds 80 % of the GPU memory (or of the host RAM
for `--device cpu`). Drop those orders, or add `--max-est-gib 14` to skip them.

### GPU (e.g. aetherion, RTX 5070 Ti)

```bash
nvidia-smi                       # no other CUDA jobs, GPU idle
cd ~/PycharmProjects/solwa-bench # a clean worktree of the commit to measure
pip install -e .
python benchmarks/bench.py --device cuda --structure ~/designs/my_cell.py \
    --orders 5,7,9,11 --batch 8 --precision c64,auto --grad off,on \
    --tag "main 5070Ti" --out bench-results/main-5070ti
```

On the 5070 Ti, prefer `c64`/`auto` (FP64 is slow on that card); complex128 belongs
on H100/H200.

For the most stable numbers, enable persistence mode and, if you have root, lock the
clocks (`sudo nvidia-smi -pm 1; sudo nvidia-smi -lgc <max SM clock>`, undo with
`sudo nvidia-smi -rgc`). The current power limit and clocks are recorded in the results
either way.

### H200 / NEMO2 (Slurm)

Use a node-local venv with the module-loaded Python as for the other NEMO2 jobs, then in
the batch script:

```bash
#SBATCH --partition=h200 --gres=gpu:1 --time=02:00:00 --exclude=g4401
python benchmarks/bench.py --device cuda --structure $HOME/designs/my_cell.py \
    --orders 7,11,15,19 --batch 8 --precision c128,auto --grad off,on \
    --tag "main H200" --out $HOME/bench-results/main-h200-$SLURM_JOB_ID
```

### CPU (e.g. the ThinkPad X1)

Thread count and pinning change CPU timings by factors, so always set both:

```bash
lscpu --extended                       # find the performance cores (e.g. CPUs 0-3)
export OMP_PROC_BIND=close OMP_PLACES=cores
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  python benchmarks/bench.py --device cpu --threads 4 --cpu-list 0-3 \
    --orders 3,5,7 --batch 4 --precision c128 --out bench-results/x1-main
```

* `--threads` sets the thread variables for each case process *before* torch starts.
  Do not call `torch.set_num_threads` in a structure file (with torch 2.16+cpu it broke
  `linalg.inv` with an MKL error).
* `systemd-run ... MemoryMax` is a hard RAM limit: a case that grows too large is killed
  (reported as `crash ... out of memory`) instead of freezing the desktop.
  The same works on aetherion for large `--offload cpu` runs (pinned memory).

### While it runs

Each case prints one line when done, e.g.

```
[3/12] solve-o9x9-B8-auto-none-batched-grad1     est.   3.10 GiB  41.20 ms/λ, 2911 MiB device  [38 s]
```

Results are appended to `results.jsonl` after every case. If a run is interrupted, start
the same command with the same `--out`: successful cases are skipped, failed ones are
tried again. A crashed or timed-out case is recorded (with its log in `logs/`) and the
run continues with the next case.

---

## 5. Results

```
bench-results/<run>/
  summary.md        human-readable tables (start here)
  solve.csv         one row per solve case (for plots / spreadsheets)
  eig.csv           one row per eig case and matrix set
  results.jsonl     everything, incl. every single run time and the per-step / per-op data
  meta.json         command, structure name + hash, full environment
  logs/<case>.log   output of each case process
  profiles/         only with --profile: <case>.trace.json and <case>.ops.txt
```

`summary.md` has a header with the environment (GPU/CPU, torch, CUDA, driver, solwa
commit, threads), the overview tables of both suites, and per solve case the step table
and the per-layer table.

Profiler traces open in [Perfetto](https://ui.perfetto.dev) or `chrome://tracing`; the step
names appear as ranges (`eig[L1]`, `layer_smatrix[L3]`, …). `<case>.ops.txt` lists the top
operators by self device time. Traces are large (tens of MB), so use `--profile` for a few
selected cases only.

To regenerate `summary.md` and the CSVs from `results.jsonl` (e.g. after an
interrupted run): `python benchmarks/report.py bench-results/<run>`.

---

## 6. Comparing two versions (the reproducible way)

1. Two clean worktrees, one per commit:
   ```bash
   git worktree add ../solwa-bench-a main
   git worktree add ../solwa-bench-b my-branch
   ```
2. In each: `pip install -e .` into its **own** venv (or reinstall before each run), then the
   **same** command with a different `--out`. bench.py records the solwa commit and
   warns if the checkout has uncommitted changes.
3. Compare:
   ```bash
   python benchmarks/compare.py bench-results/a bench-results/b
   ```
   It prints a Markdown table with time, speedup (>1 = B faster), memory and the
   difference of the objective value (should be ~1e-12 for c128 if the numerics did not
   change), and warns when the hardware, torch, threads or structure differ.

Checklist for numbers you want to publish or rely on:

* same machine, same driver, same torch, nothing else running (`nvidia-smi`, `htop`)
* `spread` below ~5 % in every case; otherwise rerun (or raise `--repeats`)
* GPU: persistence mode on, ideally locked clocks; CPU: `--threads` and `--cpu-list` set
* run A, B, A again if the difference is small: the two A runs show the noise level
* keep `meta.json` with the numbers

---

## 7. Experimental options and branches

Options that only exist on a branch are passed through as JSON, so the same suite works
for them, for example the experimental eigen reuse branch:

```bash
python benchmarks/bench.py --device cuda --orders 7,11 --batch 16 \
    --layer-kwargs '{"spectral_reuse": "default"}' --tag "exp/eig-reuse"
python benchmarks/bench.py --device cuda --rcwa-kwargs '{"factorization": "laurent"}'
```

`--layer-kwargs` is added to every `add_layer` call of the structure (arguments the
structure passes itself win).

---

## 8. Troubleshooting

| symptom | cause / fix |
|---|---|
| `CRASH: exit code -9 (killed: probably out of memory)` | host RAM; lower order/batch or use `--max-est-gib` |
| `ERROR: OutOfMemoryError` | GPU memory; same |
| `ERROR: LinAlgError ... Rayleigh anomaly` | a wavelength hits λ = period/m; change `--lam0`/`--dlam` |
| `--grad on needs a parameters() function` | add `parameters()` to the structure |
| large `spread` | other load, thermal throttling, unpinned CPU threads |
| `WARNING: solwa has uncommitted changes` | the numbers belong to no commit; commit or stash |
| step total much larger than bare time | expected for many tiny steps (sync overhead); use `--profile` |
