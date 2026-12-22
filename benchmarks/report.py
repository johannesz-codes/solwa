"""Turn a result folder of bench.py into summary.md, solve.csv and eig.csv.

python benchmarks/report.py bench-results/<run>
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    rows = [
        json.loads(ln)
        for ln in (folder / "results.jsonl").read_text().splitlines()
        if ln
    ]
    return meta, rows


def fmt(x, spec=".2f"):
    return "–" if x is None else format(x, spec)


def by_step(res):
    """Step name -> calls, inclusive/exclusive ms per run (summed over layers), GFLOP, syncs."""
    agg = defaultdict(
        lambda: {
            "calls": 0.0,
            "incl_ms": 0.0,
            "excl_ms": 0.0,
            "gflop": 0.0,
            "syncs": 0,
            "kinds": set(),
        }
    )
    for s in res["steps"]:
        a = agg[s["step"]]
        a["calls"] += s["calls"]
        a["incl_ms"] += s["incl_ms"]
        a["excl_ms"] += s["excl_ms"]
    for o in res["ops"]:
        a = agg[o["step"]]
        if o["kind"] == "host_sync":
            a["syncs"] += o["calls"]
        else:
            a["gflop"] += o["flops"] / 1e9
            a["kinds"].add(o["kind"])
    return agg


def solve_row(case, res):
    row = {
        "id": case["id"],
        "order": "x".join(map(str, case["order"])),
        "batch": case["batch"],
        "precision": case["precision"],
        "offload": case["offload"],
        "grad": int(case["grad"]),
        "mode": case["mode"],
        "status": res["status"],
    }
    if res["status"] != "ok":
        return row
    B, t = case["batch"], res["time"]["median_s"]
    flops = defaultdict(float)
    syncs = 0
    for o in res["ops"]:
        if o["kind"] == "host_sync":
            syncs += o["calls"]
        else:
            flops[o["kind"]] += o["flops"]
    total = sum(flops.values())
    steps = by_step(res)
    inst = res["instrumented_s"] * 1e3

    def share(*names):
        return sum(steps[n]["incl_ms"] for n in names if n in steps) / inst * 100

    row.update(
        ms_per_lambda=t / B * 1e3,
        spread_pct=res["time"]["iqr_s"] / t * 100,
        cold_ms_per_lambda=(res["cold_s"] or 0) / B * 1e3,
        device_peak_mib=res["device_peak_mib"],
        host_peak_increase_mib=res["host_peak_increase_mib"],
        gflop_per_lambda=total / B / 1e9,
        gflop_gemm=flops["gemm"] / B / 1e9,
        gflop_lu=flops["lu"] / B / 1e9,
        gflop_eig_est=flops["eig_est"] / B / 1e9,
        tflops=total / t / 1e12,
        host_syncs=syncs,
        eig_pct=share("eig", "eig_backward"),
        layer_smatrix_pct=share("layer_smatrix"),
        redheffer_pct=share("redheffer"),
        backward_pct=share("backward"),
        instrumented_overhead_pct=(res["instrumented_s"] / t - 1) * 100,
        objective=res["objective"],
    )
    return row


def eig_rows(case, res):
    base = {
        "id": case["id"],
        "order": "x".join(map(str, case["order"])),
        "batch": case["batch"],
        "source": case["source"],
        "grad": int(case["grad"]),
        "status": res["status"],
    }
    if res["status"] != "ok":
        return [base]
    rows = []
    for m in res["matrices"]:
        k = m["matrices"]
        rows.append(
            dict(
                base,
                layer=m["layer"],
                n=m["n"],
                matrices=k,
                dtype=m["dtype"],
                eig_ms_per_matrix=m["eig"]["time"]["median_s"] / k * 1e3,
                eig_spread_pct=m["eig"]["time"]["iqr_s"]
                / m["eig"]["time"]["median_s"]
                * 100,
                eig_in_gemms=m["eig_in_gemms"],
                inv_in_gemms=m["inv_in_gemms"],
                gemm_ms_per_matrix=m["gemm"]["time"]["median_s"] / k * 1e3,
                gemm_tflops=m["gemm_tflops"],
                eig_tflops_est=m["eig_tflops_est"],
                eig_fwd_bwd_ms_per_matrix=(
                    m["eig_fwd_bwd"]["time"]["median_s"] / k * 1e3
                    if "eig_fwd_bwd" in m
                    else None
                ),
                eig_device_peak_mib=m["eig"]["device_peak_mib"],
            )
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write(folder):
    folder = Path(folder)
    meta, rows = load(folder)
    env, st = meta["env"], meta["structure"]
    solve = [(r["case"], r["result"]) for r in rows if r["case"]["suite"] == "solve"]
    eig = [(r["case"], r["result"]) for r in rows if r["case"]["suite"] == "eig"]
    srows = [solve_row(c, r) for c, r in solve]
    erows = [e for c, r in eig for e in eig_rows(c, r)]
    write_csv(folder / "solve.csv", srows)
    write_csv(folder / "eig.csv", erows)

    hw = env.get("gpu") or env["cpu"]
    md = [
        f"# solwa benchmark {meta['tag']}".rstrip(),
        "",
        f"- started {meta['started']} on {hw} ({env['device']}), torch {env['torch']}"
        + (
            f", CUDA {env['cuda']}, {env.get('nvidia_smi', '')}"
            if env.get("cuda")
            else ""
        ),
        f"- solwa {env['solwa_version']} commit {env['solwa_git_commit'] or '?'} "
        f"({env['solwa_git_branch'] or '?'}){', DIRTY' if env['solwa_git_dirty'] else ''}",
        f"- torch threads {env['torch_threads']}, CPU affinity {len(env['cpu_affinity'])} cores, "
        f"env {env['env'] or '{}'}",
        f"- structure '{st['name']}' sha256 {st['sha256'][:16]}…, {st['layers']} layers "
        f"({st['patterned_layers']} patterned)",
        f"- command `{meta['command']}`",
        "",
    ]
    if srows:
        md += [
            "## Full solve",
            "",
            "Time: median of bare runs (device synced at both ends), spread = IQR/median. "
            "Shares come from a separate instrumented pass. FLOPs: dense linear algebra "
            "only; eig is an estimate (see README).",
            "",
            "| case | ms/λ | spread | dev peak MiB | host Δ MiB | GFLOP/λ | TFLOP/s | eig % "
            "| layer-S % | Redheffer % | bwd % | syncs | objective |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in srows:
            if r["status"] != "ok":
                md.append(f"| {r['id']} | {r['status']} |" + " |" * 11)
                continue
            md.append(
                f"| {r['id']} | {fmt(r['ms_per_lambda'])} | {fmt(r['spread_pct'], '.0f')}% "
                f"| {fmt(r['device_peak_mib'], '.0f')} | {fmt(r['host_peak_increase_mib'], '.0f')} "
                f"| {fmt(r['gflop_per_lambda'], '.1f')} | {fmt(r['tflops'], '.3f')} "
                f"| {fmt(r['eig_pct'], '.0f')} | {fmt(r['layer_smatrix_pct'], '.0f')} "
                f"| {fmt(r['redheffer_pct'], '.0f')} | {fmt(r['backward_pct'], '.0f')} "
                f"| {r['host_syncs']} | {r['objective']:.12g} |"
            )
        md.append("")
    if erows:
        md += [
            "## Isolated eigendecomposition",
            "",
            "Per matrix. 'in GEMMs' = time / time of one GEMM of the same matrices "
            "(measured, the most portable number).",
            "",
            "| case | layer | n | dtype | eig ms | spread | eig in GEMMs | inv in GEMMs "
            "| GEMM TFLOP/s | eig fwd+bwd ms | eig peak MiB |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in erows:
            if r["status"] != "ok":
                md.append(f"| {r['id']} | {r['status']} |" + " |" * 9)
                continue
            layer = "random" if r["layer"] is None else r["layer"]
            md.append(
                f"| {r['id']} | {layer} | {r['n']} | {r['dtype']} "
                f"| {fmt(r['eig_ms_per_matrix'], '.3f')} | {fmt(r['eig_spread_pct'], '.0f')}% "
                f"| {fmt(r['eig_in_gemms'], '.1f')} | {fmt(r['inv_in_gemms'], '.1f')} "
                f"| {fmt(r['gemm_tflops'], '.3f')} | {fmt(r['eig_fwd_bwd_ms_per_matrix'], '.3f')} "
                f"| {fmt(r['eig_device_peak_mib'], '.0f')} |"
            )
        md.append("")
    for case, res in solve:
        if res["status"] != "ok":
            md += [
                f"### {case['id']}: {res['status']}",
                "",
                f"`{res.get('error')}`",
                "",
            ]
            continue
        inst = res["instrumented_s"] * 1e3
        md += [
            f"### Steps of {case['id']}",
            "",
            f"Instrumented run {inst:.1f} ms (bare {res['time']['median_s'] * 1e3:.1f} ms; "
            "each step boundary syncs the device). Inclusive time contains nested steps "
            "(eig is inside modes, modes inside add_layer); exclusive does not, so the "
            "exclusive column adds up to the whole run.",
            "",
            "| step | calls/run | incl ms | excl ms | excl % | GFLOP | flop kind | syncs |",
            "|---|---|---|---|---|---|---|---|",
        ]
        agg = by_step(res)
        for name, a in sorted(agg.items(), key=lambda kv: -kv[1]["excl_ms"]):
            md.append(
                f"| {name} | {a['calls']:g} | {a['incl_ms']:.2f} | {a['excl_ms']:.2f} "
                f"| {a['excl_ms'] / inst * 100:.1f} | {a['gflop']:.2f} "
                f"| {', '.join(sorted(a['kinds'])) or '–'} | {a['syncs']} |"
            )
        md += [
            "",
            "Per layer (ms per run):",
            "",
            "| layer | add_layer | modes | eig " "| layer_smatrix |",
            "|---|---|---|---|---|",
        ]
        per = defaultdict(dict)
        for s in res["steps"]:
            if s["layer"] is not None:
                per[s["layer"]][s["step"]] = s["incl_ms"]
        for layer in sorted(per):
            p = per[layer]
            modes = p.get("modes", p.get("modes_homogeneous"))
            md.append(
                f"| {layer} | {fmt(p.get('add_layer'))} | {fmt(modes)} "
                f"| {fmt(p.get('eig'))} | {fmt(p.get('layer_smatrix'))} |"
            )
        if "profile" in res:
            md += [
                "",
                f"Profiler trace: `{res['profile']['trace']}`, "
                f"op table: `{res['profile']['ops_table']}`",
            ]
        md.append("")
    (folder / "summary.md").write_text("\n".join(md))


if __name__ == "__main__":
    write(sys.argv[1])
    print(Path(sys.argv[1]) / "summary.md")
