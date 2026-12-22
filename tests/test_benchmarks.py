"""Smoke test of the benchmark suite (benchmarks/bench.py) on the example structure."""

import json
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench.py"


def test_bench_suite_runs(device, tmp_path):
    cmd = [
        sys.executable,
        str(BENCH),
        "--device",
        str(device),
        "--suite",
        "solve,eig",
        "--orders",
        "1",
        "--batch",
        "2",
        "--grad",
        "on",
        "--eig-source",
        "structure",
        "--repeats",
        "1",
        "--warmup",
        "1",
        "--step-repeats",
        "1",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, timeout=600)
    rows = [
        json.loads(ln) for ln in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    assert [r["result"]["status"] for r in rows] == ["ok", "ok"]
    solve, eig = (r["result"] for r in rows)
    steps = {s["step"] for s in solve["steps"]}
    assert {"eig", "eig_backward", "layer_smatrix", "redheffer", "backward"} <= steps
    assert sum(o["flops"] for o in solve["ops"] if o["kind"] == "gemm") > 0
    assert [m["layer"] for m in eig["matrices"]] == [1, 3]  # the two patterned layers
    assert (tmp_path / "summary.md").exists()
