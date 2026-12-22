"""Measurement helpers for bench.py: step timers, FLOP counter, memory, environment.

Nothing here changes solwa itself. Step timing and FLOP counting patch methods of
``solwa.rcwa`` (and ``torch.linalg.eig``) only inside the ``instrument`` context,
so the bare timing runs in bench.py are never instrumented.
"""

import contextlib
import functools
import hashlib
import os
import platform
import resource
import subprocess
import sys
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import solwa
from solwa.torch_eig import Eig

# solwa.rcwa method -> step name. Steps nest (eig runs inside modes, modes inside
# add_layer), so every step is reported with inclusive and exclusive time.
STEP_METHODS = {
    "_kvectors": "kvectors",
    "_material_conv": "fourier_conv",
    "_material_conv_li": "fourier_conv_li",
    "_eigen_decomposition": "modes",
    "_eigen_decomposition_homogenous": "modes_homogeneous",
    "_solve_layer_smatrix": "layer_smatrix",
    "_offload_layer_data": "offload",
    "solve_global_smatrix": "redheffer",
    "S_parameters": "s_parameters",
}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Steps:
    """Nested step recorder.

    mode "time":    synchronized wall-clock timers (adds a device sync per step).
    mode "label":   only tracks the current step, used to attribute counted FLOPs.
    mode "profile": emits torch.profiler ranges, no timing of its own.
    """

    def __init__(self, device, mode):
        self.device, self.mode = device, mode
        self.stack = []  # frames: [name, layer, t0, time spent in child steps]
        self.stats = {}  # (name, layer) -> [calls, inclusive s, exclusive s]
        self.layer = None  # index of the layer being added, None outside add_layer

    @contextlib.contextmanager
    def step(self, name):
        layer = self.layer
        if self.mode == "profile":
            tag = name if layer is None else f"{name}[L{layer}]"
            with torch.profiler.record_function(tag):
                yield
            return
        if self.mode == "time":
            sync(self.device)
        frame = [name, layer, time.perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            if self.mode == "time":
                sync(self.device)
            self.stack.pop()
            dt = time.perf_counter() - frame[2]
            if self.stack:
                self.stack[-1][3] += dt
            s = self.stats.setdefault((name, layer), [0, 0.0, 0.0])
            s[0] += 1
            s[1] += dt
            s[2] += dt - frame[3]

    @property
    def current(self):
        if not self.stack:
            return "unattributed", self.layer
        return self.stack[-1][0], self.stack[-1][1]


class NullSteps:
    layer = None

    @contextlib.contextmanager
    def step(self, name):
        yield


@contextlib.contextmanager
def instrument(steps, on_eig=None):
    """Route solwa's internal steps, torch.linalg.eig and Eig.backward through ``steps``.

    ``on_eig(layer, matrix)`` is called with every matrix handed to torch.linalg.eig.
    """
    cls = solwa.rcwa
    saved = {attr: cls.__dict__[attr] for attr in (*STEP_METHODS, "add_layer")}
    eig, eig_backward = torch.linalg.eig, Eig.__dict__["backward"]

    def wrap(fn, name):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            with steps.step(name):
                return fn(*args, **kwargs)

        return inner

    def add_layer(self, *args, **kwargs):
        steps.layer = self.layer_N
        try:
            with steps.step("add_layer"):
                return saved["add_layer"](self, *args, **kwargs)
        finally:
            steps.layer = None

    def eig_hook(x, *args, **kwargs):
        if on_eig is not None:
            on_eig(steps.layer, x.detach().clone())
        with steps.step("eig"):
            return eig(x, *args, **kwargs)

    for attr, name in STEP_METHODS.items():
        setattr(cls, attr, wrap(saved[attr], name))
    cls.add_layer = add_layer
    torch.linalg.eig = eig_hook
    Eig.backward = staticmethod(wrap(eig_backward.__func__, "eig_backward"))
    try:
        yield steps
    finally:
        for attr, fn in saved.items():
            setattr(cls, attr, fn)
        torch.linalg.eig = eig
        Eig.backward = eig_backward


# ---------------------------------------------------------------- FLOP counting
#
# Real floating-point operations of the dense linear algebra. A complex
# multiply-add costs 4 real multiply-adds, hence the factor 4 for complex dtypes.
#   kind "gemm":     exact count of the matrix products (2mnk per real GEMM).
#   kind "lu":       textbook count of LU-based inverse / solve (2n^3 for inv,
#                    2/3 n^3 + 2 n^2 k for solve); the library may do slightly
#                    different work.
#   kind "eig_est":  ESTIMATE for the general eigensolver (Hessenberg + QR + vectors,
#                    ~25 n^3 real flops per real matrix). The real count depends on
#                    the number of QR sweeps and is not knowable from outside, so
#                    always prefer the measured eig time in GEMM units (eig suite).
# Elementwise work (exp, sqrt, FFTs of the permittivity grid) is not counted.

EIG_FLOP_FACTOR = 25.0


def _cfac(t):
    return 4 if t.is_complex() else 1


def _batch(t):
    b = 1
    for s in t.shape[:-2]:
        b *= s
    return b


def _gemm(a, b):
    return 2 * _batch(a) * a.shape[-2] * a.shape[-1] * b.shape[-1] * _cfac(a), "gemm"


def _solve(a, b):
    n = a.shape[-1]
    k = 1 if b.dim() == 1 else b.shape[-1]
    bat = max(_batch(a), _batch(b) if b.dim() > 1 else 1)
    return bat * (2 / 3 * n**3 + 2 * n**2 * k) * _cfac(a), "lu"


_RULES = {
    "mm": lambda a, b, *r: _gemm(a, b),
    "bmm": lambda a, b, *r: _gemm(a, b),
    "addmm": lambda c, a, b, *r: _gemm(a, b),
    "baddbmm": lambda c, a, b, *r: _gemm(a, b),
    "linalg_inv_ex": lambda a, *r: (
        _batch(a) * 2 * a.shape[-1] ** 3 * _cfac(a),
        "lu",
    ),
    "linalg_solve_ex": lambda a, b, *r: _solve(a, b),
    "_linalg_solve_ex": lambda a, b, *r: _solve(a, b),
    "linalg_lu_factor_ex": lambda a, *r: (
        _batch(a) * 2 / 3 * a.shape[-1] ** 3 * _cfac(a),
        "lu",
    ),
    "linalg_lu_solve": lambda lu, piv, b, *r: (
        _batch(b) * 2 * lu.shape[-1] ** 2 * b.shape[-1] * _cfac(b),
        "lu",
    ),
    "linalg_eig": lambda a, *r: (
        _batch(a) * EIG_FLOP_FACTOR * a.shape[-1] ** 3 * _cfac(a),
        "eig_est",
    ),
}


class OpCounter(TorchDispatchMode):
    """Counts dense linear algebra FLOPs and device->host syncs per step."""

    def __init__(self, steps):
        super().__init__()
        self.steps = steps
        self.ops = {}  # (step, layer, op, kind) -> [calls, flops]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if name in ("_local_scalar_dense", "_linalg_check_errors"):
            # .item()/bool(tensor), and the error check of inv/solve: on CUDA
            # each one waits for the device.
            flops, kind = 0, "host_sync"
        elif name in _RULES:
            flops, kind = _RULES[name](*args)
        else:
            return out
        step, layer = self.steps.current
        rec = self.ops.setdefault((step, layer, name, kind), [0, 0.0])
        rec[0] += 1
        rec[1] += float(flops)
        return out


# ------------------------------------------------------------------- memory


def rss_mib():
    """Current resident set size of this process (Linux)."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def peak_rss_mib():
    """High-water mark of the resident set size (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# -------------------------------------------------------------- environment

ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLAS_EMULATE_DOUBLE_PRECISION",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def _run(cmd, cwd=None):
    try:
        return subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def environment(device):
    """Everything needed to tell whether two result sets are comparable."""
    src = os.path.dirname(solwa.__file__)
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(
                (ln.split(":", 1)[1].strip() for ln in f if "model name" in ln), ""
            )
    except OSError:
        pass
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": cpu or platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "host_ram_gib": os.sysconf("SC_PAGE_SIZE")
        * os.sysconf("SC_PHYS_PAGES")
        / 2**30,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "numpy": __import__("numpy").__version__,
        "solwa_version": getattr(solwa, "__version__", ""),
        "solwa_path": src,
        "solwa_git_commit": _run(["git", "rev-parse", "HEAD"], cwd=src),
        "solwa_git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=src),
        "solwa_git_dirty": bool(
            _run(["git", "status", "--porcelain", "--", "."], cwd=src)
        ),
        "env": {k: os.environ[k] for k in ENV_VARS if k in os.environ},
        "device": str(device),
    }
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        env.update(
            gpu=p.name,
            gpu_capability=f"{p.major}.{p.minor}",
            gpu_mem_gib=p.total_memory / 2**30,
            cuda=torch.version.cuda,
            linalg_backend=str(torch.backends.cuda.preferred_linalg_library()),
            nvidia_smi=_run(
                [
                    "nvidia-smi",
                    f"--id={device.index or 0}",
                    "--query-gpu=driver_version,power.limit,clocks.max.sm,"
                    "clocks.applications.graphics,persistence_mode",
                    "--format=csv,noheader",
                ]
            ),
        )
    return env
