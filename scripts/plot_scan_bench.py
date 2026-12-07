#!/usr/bin/env python3
"""Tables + figure for slurm/scan_bench.sh (CUB vs hand-written scans vs Thrust).

usage:
  python3 scripts/plot_scan_bench.py results/scan_bench_haskell_<job>.csv \
      results/scan_bench_julia_<job>.csv --out results/scan_bench > results/scan_bench_table.md

Writes Markdown tables (stdout) and <out>.png: per GPU, scan time and total
(scan + select) time vs N per variant, and scan bandwidth (16 B x N / time:
read w + write cdf, the minimum traffic of a single-pass scan).
Only numpy + matplotlib.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict

VARS = ["cub", "cub_walk", "acc3", "blocked", "thrust"]
DESC = {"cub": "CUB DeviceScan + lower_bound/thread (pf_track_cuda)",
        "cub_walk": "CUB DeviceScan + chunked walk (32 outputs/thread)",
        "acc3": "hand: OpenACC 3-level scheme, CUDA port",
        "blocked": "hand: reduce-then-scan, warp shuffles",
        "thrust": "Thrust inclusive_scan + upper_bound"}


def f(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="results/scan_bench")
    a = ap.parse_args()
    rows = []
    for p in a.csv:
        with open(p) as fh:
            rows += list(csv.DictReader(fh))
    gpus = sorted({(r["node"], r["gpu"]) for r in rows})
    D = defaultdict(dict)
    for r in rows:
        D[(r["node"], r["gpu"])][(r["variant"], int(r["N"]))] = r

    print("# GPU resampling scan: libraries vs hand-written\n")
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"Rows: {len(rows)}; correctness failures: {len(bad)}"
          + (" (" + ", ".join(f"{r['node']} {r['variant']} N={r['N']}" for r in bad) + ")" if bad else "")
          + ".\n")
    print("Variants: " + "; ".join(f"`{v}` = {DESC[v]}" for v in VARS) + ".\n")
    for g in gpus:
        d = D[g]
        Ns = sorted({n for (_, n) in d})
        vs = [v for v in VARS if any((v, n) in d for n in Ns)]
        print(f"## {g[1]} ({g[0]})\n")
        print("Median over reps, ms. scan = CDF incl. cdf[N-1] = 1; total = scan + selection.\n")
        print("| N | " + " | ".join(f"{v} scan" for v in vs) + " | " +
              " | ".join(f"{v} total" for v in vs) + " | CPU serial (1 core) |")
        print("|---:|" + "---:|" * (2 * len(vs) + 1))
        for n in Ns:
            sc = [d[(v, n)]["scan_ms_med"] if (v, n) in d else "-" for v in vs]
            tt = [d[(v, n)]["total_ms_med"] if (v, n) in d else "-" for v in vs]
            cpu = next((d[(v, n)]["cpu_serial_ms"] for v in vs if (v, n) in d), "-")
            print(f"| {n:.0e} | " + " | ".join(f"{f(x):.4f}" if x != "-" else "-" for x in sc) + " | "
                  + " | ".join(f"{f(x):.4f}" if x != "-" else "-" for x in tt) + f" | {f(cpu):.2f} |")
        print()
        print("Scan bandwidth (GB/s, 16 B x N / median scan time) and time relative to CUB "
              "(scan only; >1 = slower than CUB):\n")
        print("| N | " + " | ".join(f"{v} GB/s" for v in vs) + " | " +
              " | ".join(f"{v} / cub" for v in vs if v != "cub") + " |")
        print("|---:|" + "---:|" * (2 * len(vs) - 1))
        for n in Ns:
            gb = [f(d[(v, n)]["scan_gbs"]) if (v, n) in d else float("nan") for v in vs]
            cub = f(d[("cub", n)]["scan_ms_med"]) if ("cub", n) in d else float("nan")
            rel = [f(d[(v, n)]["scan_ms_med"]) / cub if (v, n) in d else float("nan")
                   for v in vs if v != "cub"]
            print(f"| {n:.0e} | " + " | ".join(f"{x:.0f}" for x in gb) + " | "
                  + " | ".join(f"{x:.2f}" for x in rel) + " |")
        print()
        print("Correctness vs CPU (Kahan reference CDF + serial walk), largest N per variant:\n")
        print("| variant | N | cdf_err | CPU running-sum cdf_err | parent mismatches | unexplained | zero-weight picks | status |")
        print("|---|---:|---:|---:|---:|---:|---:|---|")
        for v in vs:
            nmax = max(n for (vv, n) in d if vv == v)
            r = d[(v, nmax)]
            print(f"| {v} | {nmax:.0e} | {f(r['cdf_err']):.1e} | {f(r['cpu_cdf_err']):.1e} | "
                  f"{r['mismatch']} | {r['unexplained']} | {r['zero_pick']} | {r['status']} |")
        print()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available: tables only)", file=sys.stderr)
        return
    fig, ax = plt.subplots(len(gpus), 3, figsize=(15, 4.2 * len(gpus)), squeeze=False)
    for gi, g in enumerate(gpus):
        d = D[g]
        for v in VARS:
            Ns = sorted(n for (vv, n) in d if vv == v)
            if not Ns:
                continue
            ax[gi][0].plot(Ns, [f(d[(v, n)]["scan_ms_med"]) for n in Ns], "o-", label=v)
            ax[gi][1].plot(Ns, [f(d[(v, n)]["total_ms_med"]) for n in Ns], "o-", label=v)
            ax[gi][2].plot(Ns, [f(d[(v, n)]["scan_gbs"]) for n in Ns], "o-", label=v)
        for k, t in enumerate(("scan (CDF) ms", "scan + selection ms", "scan GB/s (16 B x N / t)")):
            ax[gi][k].set_xscale("log")
            if k < 2:
                ax[gi][k].set_yscale("log")
            ax[gi][k].set_xlabel("N (FP64 weights)")
            ax[gi][k].set_title(f"{g[1]}: {t}", fontsize=10)
            ax[gi][k].grid(alpha=0.3, which="both")
        ax[gi][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=150)
    print(f"figure: {a.out}.png", file=sys.stderr)


if __name__ == "__main__":
    main()
