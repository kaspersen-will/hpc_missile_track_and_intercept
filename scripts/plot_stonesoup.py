#!/usr/bin/env python3
"""Tables + figures for the Stone Soup comparison (slurm/stonesoup_compare.sh).

usage:
  python3 scripts/plot_stonesoup.py --c results/ss_c_<job>.csv \
      --ss results/ss_stonesoup_<job>.csv --out results/stonesoup_<job> > results/stonesoup_<job>_table.md

--c and --ss take one or more files (e.g. C rows from the cluster, Stone Soup
rows from a laptop); --c may be omitted. Writes Markdown tables to stdout and
  <out>_accuracy.png   RMSE and impact-footprint spread vs N, per filter (radars=3)
  <out>_time.png       filter time per update vs N: pf_track 1 / 32 threads,
                       Stone Soup PF, EKF / UKF (radars=3)
  <out>_stress.png     RMSE vs prior scale (if the stress rows exist)
Only numpy + matplotlib (cluster: module load matplotlib/3.7.2-gfbf-2023a).
Time per update (both sides) = predict + weight/update + resample, no impact
ensemble: pf_track (t_predict + t_weight + t_resample) / steps; Stone Soup
the measured predict + update wall time.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict

import numpy as np


def read(paths):
    rows = []
    for p in paths or []:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def c_rows(rows):
    """pf_track CSV -> common records."""
    out = []
    for r in rows:
        steps = int(r["steps"])
        filt = (fnum(r["t_predict"]) + fnum(r["t_weight"]) + fnum(r["t_resample"]))
        out.append(dict(impl="pf_track", filter=f"pf_track {r['threads']}t",
                        threads=int(r["threads"]), N=int(r["particles"]), seed=r["seed"],
                        radars=int(r["radars"]), scale=1.0, status="ok",
                        rmse=fnum(r["rmse_pos_m"]), final=fnum(r["final_pos_err_m"]),
                        imp=fnum(r["impact_err_m"]), spread=fnum(r["impact_spread_m"]),
                        nres=fnum(r["n_resample"]), ms=1e3 * filt / steps, possd=float("nan"),
                        label=r["label"]))
    return out


def ss_rows(rows):
    out = []
    for r in rows:
        out.append(dict(impl="stonesoup", filter=f"SS {r['filter']}", threads=1,
                        N=int(r["particles"]), seed=r["seed"], radars=int(r["radars"]),
                        scale=fnum(r["prior_scale"]), status=r["status"],
                        rmse=fnum(r["rmse_pos_m"]), final=fnum(r["final_pos_err_m"]),
                        imp=fnum(r["impact_err_m"]), spread=fnum(r["impact_spread_m"]),
                        nres=fnum(r["n_resample"]), ms=fnum(r["update_mean_ms"]),
                        possd=fnum(r["final_pos_sd_m"]), label=r["label"]))
    return out


def med(v):
    v = [x for x in v if not math.isnan(x)]
    return float(np.median(v)) if v else float("nan")


def mean(v):
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def fmt(x, d=1):
    return "-" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.{d}f}"


def group(recs, keys):
    g = defaultdict(list)
    for r in recs:
        g[tuple(r[k] for k in keys)].append(r)
    return g


ORDER = {"pf_track": 0, "SS pf_rough": 1, "SS pf_mcmc": 2, "SS pf_none": 3, "SS ekf": 4, "SS ukf": 5}


def fkey(name):
    base = "pf_track" if name.startswith("pf_track") else name
    t = int(name.split()[1][:-1]) if name.startswith("pf_track") else 0
    return (ORDER.get(base, 9), t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", nargs="*", default=[])
    ap.add_argument("--ss", nargs="+", required=True)
    ap.add_argument("--out", default="results/stonesoup")
    a = ap.parse_args()
    C = c_rows(read(a.c))
    S = ss_rows(read(a.ss))
    main_s = [r for r in S if not r["label"].startswith("stress")]
    stress = [r for r in S if r["label"].startswith("stress")]
    recs = C + main_s

    print("# Stone Soup vs pf_track\n")
    print(f"C rows: {len(C)} ({', '.join(a.c) or 'none'}); Stone Soup rows: {len(S)} "
          f"({', '.join(a.ss)})\n")
    seeds = sorted({r["seed"] for r in recs}, key=lambda s: int(s))
    print(f"Seeds: {' '.join(seeds)}. Accuracy = mean over seeds (pf_track rows at every thread "
          "count are pooled: they differ only in rounding). Time = median over seeds of the "
          "filter time per update (predict + weight/update + resample, no impact ensemble). "
          "Stone Soup is one Python process, BLAS pinned to 1 thread.\n")

    for R in sorted({r["radars"] for r in recs}, reverse=True):
        print(f"## radars = {R}\n")
        print("| filter | N | runs | ok | RMSE (m) | final err (m) | impact err (m) | "
              "impact spread (m) | final pos sd (m) | resamples | ms / update |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        acc = group([r for r in recs if r["radars"] == R],
                    ["filter", "N"])
        for (f, N), rs in sorted(acc.items(), key=lambda kv: (fkey(kv[0][0]), kv[0][1])):
            ok = [r for r in rs if r["status"] == "ok"]
            print(f"| {f} | {N if N else '-'} | {len(rs)} | {len(ok)} | "
                  f"{fmt(mean([r['rmse'] for r in ok]))} | {fmt(mean([r['final'] for r in ok]))} | "
                  f"{fmt(mean([r['imp'] for r in ok]), 0)} | {fmt(mean([r['spread'] for r in ok]), 0)} | "
                  f"{fmt(mean([r['possd'] for r in ok]))} | {fmt(mean([r['nres'] for r in ok]), 0)} | "
                  f"{fmt(med([r['ms'] for r in ok]), 3)} |")
        print()

        # paired agreement and speed ratio at matched N, same seed
        cr = {(r["N"], r["seed"]): r for r in C if r["radars"] == R and r["threads"] == 1}
        cr_all = defaultdict(list)
        for r in C:
            if r["radars"] == R:
                cr_all[(r["N"], r["seed"])].append(r)
        sr = [r for r in main_s if r["radars"] == R and r["filter"] == "SS pf_rough"]
        if sr and cr_all:
            print("Paired, same seed and N: Stone Soup pf_rough (same algorithm as pf_track) "
                  "minus pf_track. `in C band` = Stone Soup value inside [min, max] of the "
                  "pf_track rows for that seed (all thread counts), widened by 10% of the "
                  "band's centre.\n")
            print("| N | seeds | mean dRMSE (m) | max abs dRMSE (m) | RMSE in C band | "
                  "mean d impact spread (m) | SS ms / C 1t ms | SS ms / C max-t ms |")
            print("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for N in sorted({r["N"] for r in sr}):
                d, dsp, inband, r1, rT = [], [], 0, [], []
                for r in sr:
                    if r["N"] != N or r["status"] != "ok" or (N, r["seed"]) not in cr_all:
                        continue
                    cs = cr_all[(N, r["seed"])]
                    cm = mean([c["rmse"] for c in cs])
                    d.append(r["rmse"] - cm)
                    dsp.append(r["spread"] - mean([c["spread"] for c in cs]))
                    lo, hi = min(c["rmse"] for c in cs), max(c["rmse"] for c in cs)
                    pad = 0.1 * 0.5 * (lo + hi)
                    inband += lo - pad <= r["rmse"] <= hi + pad
                    if (N, r["seed"]) in cr:
                        r1.append(r["ms"] / cr[(N, r["seed"])]["ms"])
                    best = max(cs, key=lambda c: c["threads"])
                    rT.append(r["ms"] / best["ms"])
                if d:
                    print(f"| {N} | {len(d)} | {np.mean(d):+.1f} | {np.max(np.abs(d)):.1f} | "
                          f"{inband}/{len(d)} | {np.mean(dsp):+.0f} | {fmt(med(r1), 1)} | "
                          f"{fmt(med(rT), 1)} |")
            print()

    if stress:
        print("## Stress: prior offset and sd scaled (Stone Soup only)\n")
        print("| filter | N | prior scale | runs | ok (finite) | RMSE (m) median | "
              "RMSE < 100 m | impact err (m) median |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        g = group(stress, ["filter", "N", "scale"])
        for (f, N, sc), rs in sorted(g.items(), key=lambda kv: (fkey(kv[0][0]), kv[0][1], kv[0][2])):
            ok = [r for r in rs if r["status"] == "ok"]
            good = sum(1 for r in ok if r["rmse"] < 100)
            print(f"| {f} | {N if N else '-'} | {sc:g} | {len(rs)} | {len(ok)} | "
                  f"{fmt(med([r['rmse'] for r in ok]))} | {good}/{len(rs)} | "
                  f"{fmt(med([r['imp'] for r in ok]), 0)} |")
        print()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available: tables only)", file=sys.stderr)
        return

    R0 = 3 if any(r["radars"] == 3 for r in recs) else max(r["radars"] for r in recs)
    pf_like = sorted({r["filter"] for r in recs if r["radars"] == R0 and r["N"] > 0}, key=fkey)
    kf = sorted({r["filter"] for r in recs if r["radars"] == R0 and r["N"] == 0}, key=fkey)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    col = {f: colors[i % len(colors)] for i, f in enumerate(pf_like + kf)}

    # accuracy
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for f in pf_like:
        g = group([r for r in recs if r["radars"] == R0 and r["filter"] == f and r["status"] == "ok"], ["N"])
        Ns = sorted(g)
        for k, (key, lab) in enumerate((("rmse", "position RMSE (m)"), ("spread", "impact footprint spread (m)"))):
            ax[k].plot([n[0] for n in Ns], [mean([r[key] for r in g[n]]) for n in Ns], "o-",
                       color=col[f], label=f)
            ax[k].set_ylabel(lab)
    for f in kf:
        rs = [r for r in recs if r["radars"] == R0 and r["filter"] == f and r["status"] == "ok"]
        for k, key in enumerate(("rmse", "spread")):
            ax[k].axhline(mean([r[key] for r in rs]), color=col[f], ls="--", label=f"{f} (no particles)")
    for k in range(2):
        ax[k].set_xscale("log")
        ax[k].set_xlabel("particles N")
        ax[k].grid(alpha=0.3)
        ax[k].set_yscale("log")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Accuracy on identical inputs, mean over seeds (radars = {R0})")
    fig.tight_layout()
    fig.savefig(a.out + "_accuracy.png", dpi=150)

    # time
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for f in pf_like:
        g = group([r for r in recs if r["radars"] == R0 and r["filter"] == f and r["status"] == "ok"], ["N"])
        Ns = sorted(g)
        ax.plot([n[0] for n in Ns], [med([r["ms"] for r in g[n]]) for n in Ns], "o-", color=col[f], label=f)
    for f in kf:
        rs = [r for r in recs if r["radars"] == R0 and r["filter"] == f and r["status"] == "ok"]
        ax.axhline(med([r["ms"] for r in rs]), color=col[f], ls="--", label=f)
    ax.axhline(100, color="k", lw=0.8, ls=":", label="100 ms deadline")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("particles N"); ax.set_ylabel("ms per update (filter only)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title(f"Time per update, median over seeds (radars = {R0})")
    fig.tight_layout()
    fig.savefig(a.out + "_time.png", dpi=150)

    if stress:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for f in sorted({r["filter"] for r in stress}, key=fkey):
            g = group([r for r in stress if r["filter"] == f], ["scale"])
            sc = sorted(g)
            y = [med([r["rmse"] if r["status"] == "ok" else float("inf") for r in g[s]]) for s in sc]
            ax.plot([s[0] for s in sc], y, "o-", label=f)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("prior offset and sd scale (1 = pf_track's 200 m / 30 m/s)")
        ax.set_ylabel("position RMSE (m), median over seeds")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.set_title("Coarse initial cue (Stone Soup only)")
        fig.tight_layout()
        fig.savefig(a.out + "_stress.png", dpi=150)
    print(f"figures: {a.out}_accuracy.png, {a.out}_time.png" + (f", {a.out}_stress.png" if stress else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
