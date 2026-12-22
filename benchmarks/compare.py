"""Compare two result folders of bench.py case by case.

    python benchmarks/compare.py bench-results/main bench-results/my-branch

Speedup > 1 means the second folder (B) is faster. Prints a Markdown table.
"""

import sys

import report


def main(a, b):
    meta_a, rows_a = report.load(a)
    meta_b, rows_b = report.load(b)
    for name, m in (("A", meta_a), ("B", meta_b)):
        e = m["env"]
        print(
            f"- {name}: {a if name == 'A' else b}: {e.get('gpu') or e['cpu']}, torch "
            f"{e['torch']}, solwa {e['solwa_git_commit'][:8]}"
            f"{' DIRTY' if e['solwa_git_dirty'] else ''}, structure "
            f"{m['structure']['name']} {m['structure']['sha256'][:12]}"
        )
    if meta_a["structure"]["sha256"] != meta_b["structure"]["sha256"]:
        print("- WARNING: different structure files")
    for key in ("gpu", "cpu", "torch", "torch_threads"):
        if meta_a["env"].get(key) != meta_b["env"].get(key):
            print(
                f"- WARNING: {key} differs ({meta_a['env'].get(key)} vs {meta_b['env'].get(key)})"
            )
    print()

    def index(rows):
        out = {}
        for r in rows:
            case, res = r["case"], r["result"]
            if case["suite"] == "solve":
                out[case["id"]] = report.solve_row(case, res)
            else:
                for e in report.eig_rows(case, res):
                    layer = "random" if e.get("layer") is None else f"L{e['layer']}"
                    out[f"{case['id']} {layer}"] = e
        return out

    ia, ib = index(rows_a), index(rows_b)
    print("| case | A ms | B ms | speedup | A MiB | B MiB | Δ objective |")
    print("|---|---|---|---|---|---|---|")
    for k in [k for k in ia if k in ib]:
        ra, rb = ia[k], ib[k]
        if ra["status"] != "ok" or rb["status"] != "ok":
            print(f"| {k} | {ra['status']} | {rb['status']} | | | | |")
            continue
        if "ms_per_lambda" in ra:  # solve: per wavelength
            ta, tb = ra["ms_per_lambda"], rb["ms_per_lambda"]
            ma, mb = ra["device_peak_mib"], rb["device_peak_mib"]
            if ma is None:
                ma, mb = ra["host_peak_increase_mib"], rb["host_peak_increase_mib"]
            dobj = abs(ra["objective"] - rb["objective"])
            dobj = f"{dobj:.1e}"
        else:  # eig: per matrix
            ta, tb = ra["eig_ms_per_matrix"], rb["eig_ms_per_matrix"]
            ma, mb = ra["eig_device_peak_mib"], rb["eig_device_peak_mib"]
            dobj = ""
        print(
            f"| {k} | {ta:.3f} | {tb:.3f} | {ta / tb:.2f}x | {report.fmt(ma, '.0f')} "
            f"| {report.fmt(mb, '.0f')} | {dobj} |"
        )
    missing = sorted(set(ia) ^ set(ib))
    if missing:
        print(f"\nOnly in one folder: {', '.join(missing)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
