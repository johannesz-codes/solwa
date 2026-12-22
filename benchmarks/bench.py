"""Reproducible performance benchmarks for solwa.

Two suites, each case in a fresh Python process:

* ``solve``: full simulation (build layers, global S-matrix, objective, optional
  backward) of a plug-in structure file. Reports time, peak memory, FLOPs and the
  time spent in each step.
* ``eig``: the eigendecomposition in isolation, on the real layer matrices of the
  structure and on random matrices, with a GEMM and an inverse of the same size as
  yardstick.

Full guide: benchmarks/README.md.  Quick start:

    python benchmarks/bench.py --device cpu --orders 3,5 --out bench-results/try
"""

import argparse
import datetime
import importlib.util
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_STRUCTURE = HERE / "structures" / "example_cell.py"
RESULT_TAG = "@@BENCH "


# =========================================================== child process side


def load_structure(path):
    spec = importlib.util.spec_from_file_location("bench_structure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("PERIOD", "build"):
        if not hasattr(mod, attr):
            raise AttributeError(
                f"{path} must define {attr} (see benchmarks/README.md)"
            )
    return mod


def default_objective(sim):
    """Zeroth-order R + T for x-polarized input, summed over wavelengths."""
    r = sim.S_parameters(orders=[0, 0], port="reflection", polarization="xx")
    t = sim.S_parameters(orders=[0, 0], port="transmission", polarization="xx")
    return (r.abs() ** 2 + t.abs() ** 2).sum()


class Runner:
    """Builds and solves the structure for one case."""

    def __init__(self, case, struct, torch, solwa):
        self.case, self.struct, self.torch, self.solwa = case, struct, torch, solwa
        self.dev = torch.device(case["device"])
        prec = case["precision"]
        self.cdtype = torch.complex128 if prec == "c128" else torch.complex64
        self.rdtype = torch.float64 if prec == "c128" else torch.float32
        lam0 = (
            case["lam0"] if case["lam0"] is not None else getattr(struct, "LAM0", 600.0)
        )
        self.lams = lam0 + case["dlam"] * torch.arange(
            case["batch"], dtype=self.rdtype, device=self.dev
        )
        self.params = {}
        if hasattr(struct, "parameters"):
            self.params = dict(struct.parameters(self.rdtype, self.dev))
        if case.get("grad") and not self.params:
            raise ValueError("--grad on needs a parameters() function in the structure")

    def new_sim(self, lam):
        c = self.case
        kw = dict(
            freq=1.0 / lam,
            order=c["order"],
            L=list(self.struct.PERIOD),
            dtype=self.cdtype,
            device=self.dev,
            auto_precision=c["precision"] == "auto",
            offload_device=(
                None if c["offload"] == "none" else self.torch.device(c["offload"])
            ),
        )
        kw.update(c["rcwa_kwargs"])
        sim = self.solwa.rcwa(**kw)
        if c["layer_kwargs"]:
            add_layer = sim.add_layer
            sim.add_layer = lambda *a, **k: add_layer(*a, **{**c["layer_kwargs"], **k})
        return sim

    def build(self, lam, params, steps):
        with steps.step("build"):
            sim = self.new_sim(lam)
            self.struct.build(sim, lam, params)
        return sim

    def run(self, steps):
        """One full solve of all wavelengths; returns the objective (a tensor)."""
        params = {
            k: v.detach().clone().requires_grad_(bool(self.case.get("grad")))
            for k, v in self.params.items()
        }
        objective = getattr(self.struct, "objective", default_objective)
        lams = self.lams if self.case["mode"] == "batched" else list(self.lams)
        total = 0.0
        for lam in [lams] if self.case["mode"] == "batched" else lams:
            sim = self.build(lam, params, steps)
            sim.solve_global_smatrix()
            with steps.step("objective"):
                total = total + objective(sim)
        if self.case.get("grad"):
            with steps.step("backward"):
                total.backward()
        return total


def timed_runs(fn, n, dev, torch, sync):
    """Bare runs: wall time with a device sync at both ends, plus peak device memory."""
    times, peaks, reserved, out = [], [], [], None
    for _ in range(n):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
        sync(dev)
        t0 = time.perf_counter()
        out = fn()
        sync(dev)
        times.append(time.perf_counter() - t0)
        if dev.type == "cuda":
            peaks.append((torch.cuda.max_memory_allocated(dev) - base) / 2**20)
            reserved.append(torch.cuda.max_memory_reserved(dev) / 2**20)
    return times, peaks, reserved, out


def stats(times):
    q = statistics.quantiles(times, n=4) if len(times) > 1 else [times[0]] * 3
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "iqr_s": q[2] - q[0],
        "all_s": times,
    }


def step_table(steps, runs):
    rows = []
    for (name, layer), (calls, incl, excl) in sorted(
        steps.stats.items(), key=lambda kv: (str(kv[0][1]), kv[0][0])
    ):
        rows.append(
            {
                "step": name,
                "layer": layer,
                "calls": calls / runs,
                "incl_ms": incl / runs * 1e3,
                "excl_ms": excl / runs * 1e3,
            }
        )
    return rows


def flop_table(counter):
    return [
        {"step": s, "layer": layer, "op": op, "kind": kind, "calls": c, "flops": f}
        for (s, layer, op, kind), (c, f) in counter.ops.items()
    ]


def child_info(case):
    """Environment plus layer count of the structure (built at order 1 on CPU)."""
    import torch
    import solwa
    import measure

    out = {"env": measure.environment(torch.device(case["device"]))}
    struct = load_structure(case["structure"])
    probe = dict(
        case,
        device="cpu",
        order=[1, 1],
        batch=1,
        precision="c128",
        offload="none",
        grad=False,
        mode="batched",
        rcwa_kwargs={},
        layer_kwargs={},
    )
    r = Runner(probe, struct, torch, solwa)
    eigs = []  # homogeneous layers are solved analytically, patterned ones call eig
    with measure.instrument(
        measure.Steps(torch.device("cpu"), "label"),
        on_eig=lambda layer, m: eigs.append(layer),
    ):
        sim = r.build(r.lams, r.params, measure.NullSteps())
    out["layers"] = sim.layer_N
    out["patterned"] = len(set(eigs))
    out["structure_name"] = getattr(struct, "NAME", Path(case["structure"]).stem)
    out["structure_sha256"] = measure.sha256(case["structure"])
    return out


def child_solve(case):
    import torch
    import solwa
    import measure

    dev = torch.device(case["device"])
    torch.manual_seed(case["seed"])
    runner = Runner(case, load_structure(case["structure"]), torch, solwa)
    null = measure.NullSteps()
    rss0 = measure.rss_mib()

    warm, _, _, _ = timed_runs(
        lambda: runner.run(null), case["warmup"], dev, torch, measure.sync
    )
    times, peaks, reserved, val = timed_runs(
        lambda: runner.run(null), case["repeats"], dev, torch, measure.sync
    )
    res = {
        "time": stats(times),
        "cold_s": warm[0] if warm else None,
        "objective": float(val.detach()),
        "device_peak_mib": max(peaks) if peaks else None,
        "device_reserved_mib": max(reserved) if reserved else None,
        "host_peak_increase_mib": measure.peak_rss_mib() - rss0,
    }
    del val

    st = measure.Steps(dev, "time")
    with measure.instrument(st):
        t0 = time.perf_counter()
        for _ in range(case["step_repeats"]):
            runner.run(st)
        measure.sync(dev)
        res["instrumented_s"] = (time.perf_counter() - t0) / case["step_repeats"]
    res["steps"] = step_table(st, case["step_repeats"])

    lab = measure.Steps(dev, "label")
    with measure.instrument(lab), measure.OpCounter(lab) as oc:
        runner.run(lab)
    res["ops"] = flop_table(oc)

    if case["profile"]:
        res["profile"] = profile(runner.run, case, dev, torch, measure)
    return res


def profile(run, case, dev, torch, measure):
    """One run under torch.profiler with step ranges; writes trace and op table."""
    steps = measure.Steps(dev, "profile")
    acts = [torch.profiler.ProfilerActivity.CPU]
    if dev.type == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    base = Path(case["out"]) / "profiles" / case["id"]
    base.parent.mkdir(parents=True, exist_ok=True)
    with (
        measure.instrument(steps),
        torch.profiler.profile(
            activities=acts, profile_memory=True, record_shapes=True
        ) as prof,
    ):
        run(steps)
        measure.sync(dev)
    prof.export_chrome_trace(str(base) + ".trace.json")
    key = "self_cuda_time_total" if dev.type == "cuda" else "self_cpu_time_total"
    Path(str(base) + ".ops.txt").write_text(
        prof.key_averages().table(sort_by=key, row_limit=40)
    )
    return {"trace": str(base) + ".trace.json", "ops_table": str(base) + ".ops.txt"}


def child_eig(case):
    import torch
    import solwa
    import measure
    from solwa.torch_eig import Eig

    dev = torch.device(case["device"])
    torch.manual_seed(case["seed"])
    cdt = torch.complex64 if case["precision"] == "c64" else torch.complex128
    n = 2 * (2 * case["order"][0] + 1) * (2 * case["order"][1] + 1)

    if case["source"] == "random":
        mats = [(None, torch.randn(case["batch"], n, n, dtype=cdt, device=dev))]
    else:  # the matrices solwa actually hands to torch.linalg.eig for this structure
        mats = []
        runner = Runner(
            dict(case, offload="none", grad=False, mode="batched"),
            load_structure(case["structure"]),
            torch,
            solwa,
        )
        skip = solwa.rcwa._solve_layer_smatrix  # not needed to get the eig inputs
        solwa.rcwa._solve_layer_smatrix = lambda self: None
        try:
            with measure.instrument(
                measure.Steps(dev, "label"),
                on_eig=lambda layer, m: mats.append((layer, m)),
            ):
                runner.build(runner.lams, runner.params, measure.NullSteps())
        finally:
            solwa.rcwa._solve_layer_smatrix = skip
        del runner
        if not mats:
            raise RuntimeError(
                "the structure has no patterned layer, nothing to diagonalize"
            )

    def bench(fn):
        measure.sync(dev)
        times, peaks, _, _ = timed_runs(fn, case["warmup"], dev, torch, measure.sync)
        times, peaks, _, _ = timed_runs(fn, case["repeats"], dev, torch, measure.sync)
        return {"time": stats(times), "device_peak_mib": max(peaks) if peaks else None}

    rows = []
    for layer, A in mats:
        A = A.to(cdt)
        bat = A.numel() // (n * n)
        g_flops = bat * 8 * n**3
        r = {
            "layer": layer,
            "n": n,
            "matrices": bat,
            "dtype": str(cdt).replace("torch.", ""),
            "eig": bench(lambda: torch.linalg.eig(A)),
            "gemm": bench(lambda: A @ A),
            "inv": bench(lambda: torch.linalg.inv(A)),
        }
        if case["grad"]:
            cw = torch.randn(A.shape[:-1], dtype=cdt, device=dev)
            cv = torch.randn(A.shape, dtype=cdt, device=dev)

            def eig_grad():
                X = A.clone().requires_grad_(True)
                w, v = Eig.apply(X)
                torch.real((w * cw).sum() + (v * cv).sum()).backward()
                return X.grad

            r["eig_fwd_bwd"] = bench(eig_grad)
        t_g = r["gemm"]["time"]["median_s"]
        r["gemm_tflops"] = g_flops / t_g / 1e12
        r["eig_in_gemms"] = r["eig"]["time"]["median_s"] / t_g
        r["inv_in_gemms"] = r["inv"]["time"]["median_s"] / t_g
        r["eig_tflops_est"] = (
            bat
            * measure.EIG_FLOP_FACTOR
            * 4
            * n**3
            / r["eig"]["time"]["median_s"]
            / 1e12
        )
        rows.append(r)
    return {"matrices": rows}


def child_main(case):
    if case.get("cpu_list"):
        os.sched_setaffinity(0, parse_cpus(case["cpu_list"]))
    sys.path.insert(0, str(HERE))
    warnings.filterwarnings("ignore", message="Support for batched wavelengths")
    fn = {"info": child_info, "solve": child_solve, "eig": child_eig}[case["suite"]]
    try:
        res = {"status": "ok", **fn(case)}
    except Exception as e:  # report and let the parent continue with the next case
        import traceback

        traceback.print_exc()
        res = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    print(RESULT_TAG + json.dumps(res), flush=True)


# ========================================================== parent process side


def parse_cpus(spec):
    cpus = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def parse_order(s):
    ox, _, oy = s.partition("x")
    return [int(ox), int(oy or ox)]


def csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def run_child(case, args, log):
    env = dict(os.environ)
    if args.threads:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[k] = str(args.threads)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_child", json.dumps(case)]
    try:
        p = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=args.timeout
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"no result after {args.timeout} s"}
    log.write_text(p.stdout + p.stderr)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(RESULT_TAG):
            return json.loads(line[len(RESULT_TAG) :])
    killed = " (killed: probably out of memory)" if p.returncode in (-9, 137) else ""
    return {"status": "crash", "error": f"exit code {p.returncode}{killed}, see {log}"}


def estimate_gib(case, layers, patterned):
    """Rough peak device memory, VRAM model fitted on solwa 0.3 (5070 Ti, 2026-11).

    Peak ~ B N^2 (c0 + c L) elements with N = (2ox+1)(2oy+1); only a guide.
    """
    if case["suite"] == "eig":  # matrices, eigenvectors, workspace (+ P, Q per layer)
        n = 2 * (2 * case["order"][0] + 1) * (2 * case["order"][1] + 1)
        item = 8 if case["precision"] == "c64" else 16
        per = 8 + (3 * layers if case["source"] == "structure" else 0)
        return per * case["batch"] * n * n * item / 2**30
    N = (2 * case["order"][0] + 1) * (2 * case["order"][1] + 1)
    L = layers
    item = 16 if case["precision"] == "c128" else 8
    B = case["batch"] if case["mode"] == "batched" else 1
    off = case["offload"] != "none"
    if case["grad"]:
        per = 263 * patterned + 133 * (L - patterned) + 28 * L * (L - 1) / 2
    else:
        per = (27 if off else 84) * L
    return B * N * N * ((130 if off else 90) + per) * item / 2**30


def make_cases(args):
    common = dict(
        device=args.device,
        structure=str(Path(args.structure).resolve()),
        lam0=args.lam0,
        dlam=args.dlam,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        cpu_list=args.cpu_list,
        rcwa_kwargs=json.loads(args.rcwa_kwargs),
        layer_kwargs=json.loads(args.layer_kwargs),
        out=str(args.out),
    )
    orders = [parse_order(o) for o in csv_list(args.orders)]
    batches = [int(b) for b in csv_list(args.batch)]
    grads = [g == "on" for g in csv_list(args.grad)]
    cases = []
    if "solve" in csv_list(args.suite):
        for o, b, p, off, g, m in itertools.product(
            orders,
            batches,
            csv_list(args.precision),
            csv_list(args.offload),
            grads,
            csv_list(args.mode),
        ):
            cases.append(
                dict(
                    common,
                    suite="solve",
                    order=o,
                    batch=b,
                    precision=p,
                    offload=off,
                    grad=g,
                    mode=m,
                    step_repeats=args.step_repeats,
                    profile=args.profile,
                )
            )
    if "eig" in csv_list(args.suite):
        # auto_precision diagonalizes in complex128, so it is the c128 eig case
        precs = sorted(
            {"c64" if p == "c64" else "c128" for p in csv_list(args.precision)}
        )
        for o, b, p, src, g in itertools.product(
            orders, batches, precs, csv_list(args.eig_source), grads
        ):
            cases.append(
                dict(
                    common,
                    suite="eig",
                    order=o,
                    batch=b,
                    precision=p,
                    source=src,
                    grad=g,
                    offload="none",
                    mode="batched",
                )
            )
    for c in cases:
        o = "x".join(map(str, c["order"]))
        extra = f"{c['offload']}-{c['mode']}" if c["suite"] == "solve" else c["source"]
        c["id"] = (
            f"{c['suite']}-o{o}-B{c['batch']}-{c['precision']}-{extra}"
            f"-grad{int(c['grad'])}"
        )
    return cases


def describe(res, case):
    if res["status"] != "ok":
        return f"{res['status'].upper()}: {res.get('error')}"
    if case["suite"] == "solve":
        t = res["time"]["median_s"] / case["batch"] * 1e3
        mem = res["device_peak_mib"]
        mem = (
            f"{mem:.0f} MiB device"
            if mem is not None
            else f"{res['host_peak_increase_mib']:.0f} MiB host"
        )
        return f"{t:.2f} ms/λ, {mem}"
    m = res["matrices"][0]
    return (
        f"eig {m['eig']['time']['median_s'] / m['matrices'] * 1e3:.2f} ms/matrix "
        f"({m['eig_in_gemms']:.1f} GEMMs), {len(res['matrices'])} matrix set(s)"
    )


def parent_main(args):
    import report

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir(exist_ok=True)
    cases = make_cases(args)
    info = run_child(
        dict(
            suite="info",
            device=args.device,
            structure=str(Path(args.structure).resolve()),
            lam0=args.lam0,
            dlam=args.dlam,
            cpu_list=args.cpu_list,
        ),
        args,
        args.out / "logs" / "info.log",
    )
    if info["status"] != "ok":
        sys.exit(f"Could not set up the benchmark: {info['error']}")
    env = info["env"]
    meta = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "tag": args.tag,
        "structure": {
            "name": info["structure_name"],
            "sha256": info["structure_sha256"],
            "layers": info["layers"],
            "patterned_layers": info["patterned"],
        },
        "env": env,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    limit = env.get("gpu_mem_gib", env["host_ram_gib"])
    print(
        f"{env.get('gpu', env['cpu'])} | torch {env['torch']} | solwa "
        f"{env['solwa_version']} {env['solwa_git_commit'][:8]}"
        f"{' (dirty)' if env['solwa_git_dirty'] else ''} | threads {env['torch_threads']}"
    )
    print(
        f"structure '{info['structure_name']}': {info['layers']} layers, "
        f"{info['patterned']} patterned | {len(cases)} cases -> {args.out}"
    )
    if env["solwa_git_dirty"]:
        print(
            "WARNING: solwa has uncommitted changes; results are not tied to a commit."
        )

    results_file = args.out / "results.jsonl"
    done = set()
    if results_file.exists():  # resume an interrupted run
        rows = [json.loads(ln) for ln in results_file.read_text().splitlines() if ln]
        done = {r["case"]["id"] for r in rows if r["result"]["status"] == "ok"}
    for i, case in enumerate(cases, 1):
        est = estimate_gib(case, info["layers"], info["patterned"])
        head = f"[{i}/{len(cases)}] {case['id']:<48} est. {est:6.2f} GiB"
        if case["id"] in done:
            print(f"{head}  already done, skipped")
            continue
        if args.dry_run:
            print(
                head + (f"  above 80% of {limit:.0f} GiB!" if est > 0.8 * limit else "")
            )
            continue
        if args.max_est_gib is not None and est > args.max_est_gib:
            print(f"{head}  SKIPPED (estimate above --max-est-gib {args.max_est_gib})")
            continue
        print(head, end="  ", flush=True)
        t0 = time.time()
        res = run_child(case, args, args.out / "logs" / f"{case['id']}.log")
        print(f"{describe(res, case)}  [{time.time() - t0:.0f} s]", flush=True)
        with results_file.open("a") as f:
            f.write(json.dumps({"case": case, "result": res}) + "\n")
    if not args.dry_run and results_file.exists():
        report.write(args.out)
        print(f"Summary: {args.out / 'summary.md'}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--_child":
        return child_main(json.loads(sys.argv[2]))
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser(
        description="Reproducible solwa benchmarks. Comma-separated options span a grid of "
        "cases; every case runs in its own process. Guide: benchmarks/README.md",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--device",
        required=True,
        help="cpu, cuda or cuda:N (never chosen automatically)",
    )
    ap.add_argument(
        "--structure",
        default=str(DEFAULT_STRUCTURE),
        help="structure file (see README)",
    )
    ap.add_argument("--suite", default="solve,eig", help="solve, eig or both")
    ap.add_argument(
        "--orders", default="3,5,7", help="Fourier orders, '7' or '7x3' (x by y)"
    )
    ap.add_argument("--batch", default="8", help="wavelengths per case")
    ap.add_argument(
        "--precision", default="c128", help="c64, c128, auto (auto_precision)"
    )
    ap.add_argument("--offload", default="none", help="none or a device such as cpu")
    ap.add_argument("--grad", default="off", help="off, on (adds the backward pass)")
    ap.add_argument(
        "--mode",
        default="batched",
        help="batched: one sim for all wavelengths; loop: one sim per wavelength",
    )
    ap.add_argument(
        "--eig-source",
        default="structure,random",
        help="eig suite matrices: structure (real layer matrices), random",
    )
    ap.add_argument(
        "--lam0",
        type=float,
        default=None,
        help="first wavelength (default: LAM0 of the structure, else 600)",
    )
    ap.add_argument("--dlam", type=float, default=1.0, help="wavelength spacing")
    ap.add_argument("--repeats", type=int, default=5, help="timed runs per case")
    ap.add_argument("--warmup", type=int, default=2, help="untimed runs before")
    ap.add_argument(
        "--step-repeats", type=int, default=3, help="runs of the per-step timing pass"
    )
    ap.add_argument(
        "--profile",
        action="store_true",
        help="also write a torch.profiler trace per solve case",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=None,
        help="sets OMP/MKL/OPENBLAS_NUM_THREADS for the cases",
    )
    ap.add_argument(
        "--cpu-list", default=None, help="pin cases to these CPUs, e.g. 0-3"
    )
    ap.add_argument(
        "--rcwa-kwargs", default="{}", help="JSON, extra solwa.rcwa(...) arguments"
    )
    ap.add_argument(
        "--layer-kwargs", default="{}", help="JSON, extra add_layer(...) arguments"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per case")
    ap.add_argument(
        "--max-est-gib",
        type=float,
        default=None,
        help="skip cases whose memory estimate exceeds this",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="result folder (default bench-results/<timestamp>)",
    )
    ap.add_argument("--tag", default="", help="free label stored with the results")
    ap.add_argument(
        "--dry-run", action="store_true", help="list cases and memory estimates only"
    )
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("bench-results") / datetime.datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        )
    parent_main(args)


if __name__ == "__main__":
    main()
