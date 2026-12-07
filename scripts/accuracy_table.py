#!/usr/bin/env python3
"""Multi-seed accuracy table + plot for slurm/accuracy_seeds.sh.

usage: python3 scripts/accuracy_table.py results/accuracy_<jobid>.csv \
           [--ref results/opt_resample_37988.csv results/baseline_34211.csv] \
           > results/accuracy_<jobid>_table.md

Groups rows by (particles, radars). For each metric prints mean +- sample sd,
min and max over seeds, and the number of seeds. A seed that ran for some
configurations but not for others is reported as missing (failed run).
--ref: older single-seed CSVs; their median at the same (particles, radars)
is shown with its position inside the multi-seed distribution (z-score), so
the old "indicative" numbers can be judged.

Writes results/<stem>_accuracy.png (one panel per metric, one dot per seed).
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

METRICS = [("rmse_pos_m", "position RMSE (m)"),
           ("final_pos_err_m", "final position error (m)"),
           ("impact_err_m", "impact-point error (m)"),
           ("impact_spread_m", "impact spread, 1 sigma radial (m)")]


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def key(r):
    return int(r["particles"]), int(r["radars"])


def name(k):
    n, rad = k
    e = round(math.log10(n))
    ns = f"1e{e}" if 10 ** e == n else str(n)
    return f"N={ns}, {rad} radars"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--ref", nargs="*", default=[])
    a = ap.parse_args()
    rows = load([a.csv])
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    all_seeds = sorted({int(r["seed"]) for r in rows})
    order = sorted(groups, key=lambda k: (k[1] != 3, k[0], k[1]))
    first = rows[0]
    ref = defaultdict(list)
    for r in load(a.ref):  # same run length only; any thread count / resample mode
        if key(r) in groups and r["steps"] == first["steps"] and r["ensemble"] == first["ensemble"]:
            ref[key(r)].append(r)

    print(f"# Multi-seed accuracy ({Path(a.csv).stem})\n")
    print(f"pf_track, {first['threads']} threads, {first['steps']} steps, ensemble "
          f"{first['ensemble']}, resample {first['resample_mode']}. Seeds: "
          f"{', '.join(map(str, all_seeds))} ({len(all_seeds)}). "
          "mean +- sample sd [min, max] over seeds.\n")
    print("| configuration | seeds | " + " | ".join(lbl for _, lbl in METRICS) + " | resamples |")
    print("|---|---|" + "---|" * (len(METRICS) + 1))
    for k in order:
        g = groups[k]
        missing = sorted(set(all_seeds) - {int(r["seed"]) for r in g})
        cells = []
        for m, _ in METRICS + [("n_resample", "")]:
            v = [float(r[m]) for r in g]
            sd = st.stdev(v) if len(v) > 1 else float("nan")
            cells.append(f"{st.mean(v):.0f} +- {sd:.0f} [{min(v):.0f}, {max(v):.0f}]")
        miss = f" (missing {', '.join(map(str, missing))})" if missing else ""
        print(f"| {name(k)} | {len(g)}{miss} | " + " | ".join(cells) + " |")

    if ref:
        print("\n## Single-seed reference runs vs the multi-seed distribution\n")
        print("Median of the reference rows at the same N, radar count, steps and ensemble "
              "(all thread counts and resample modes: the RNG does not depend on the thread "
              "count); z = (ref - mean) / sd.\n")
        print("| configuration | reference rows | " + " | ".join(lbl for _, lbl in METRICS) + " |")
        print("|---|---|" + "---|" * len(METRICS))
        for k in order:
            if k not in ref:
                continue
            rr = ref[k]
            th = sorted({int(r["threads"]) for r in rr})
            src = (f"{len(rr)} rows, seed {'/'.join(sorted({r['seed'] for r in rr}))}, "
                   f"{th[0]}-{th[-1]} threads")
            cells = []
            for m, _ in METRICS:
                v = [float(r[m]) for r in groups[k]]
                x = st.median(float(r[m]) for r in rr)
                sd = st.stdev(v) if len(v) > 1 else float("nan")
                z = (x - st.mean(v)) / sd if sd and sd == sd else float("nan")
                cells.append(f"{x:.0f} (z {z:+.1f})")
            print(f"| {name(k)} | {src} | " + " | ".join(cells) + " |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available: no plot)")
        return
    INK, INK2, GRID, SURF, BLUE = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb", "#2a78d6"
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 3.6))
    for ax, (m, lbl) in zip(axes, METRICS):
        for i, k in enumerate(order):
            v = [float(r[m]) for r in groups[k]]
            xs = [i - 0.1 + 0.05 * ((j % 5) - 2) for j in range(len(v))]
            ax.scatter(xs, v, s=12, color=BLUE, alpha=0.6, zorder=3)
            mu = st.mean(v)
            sd = st.stdev(v) if len(v) > 1 else 0
            ax.errorbar([i + 0.3], [mu], yerr=[sd], fmt="o", color=INK, ms=4, capsize=3, zorder=4)
            if k in ref:
                ax.scatter([i + 0.3], [st.median(float(r[m]) for r in ref[k])], marker="x",
                           color="#eb6834", s=30, zorder=5)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([name(k).replace(", ", "\n") for k in order], fontsize=7)
        ax.set_title(lbl, fontsize=9)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("metres")
    fig.suptitle(f"Accuracy over {len(all_seeds)} seeds (dots = seeds, black = mean +- sd"
                 + (", x = old single-seed run" if ref else "") + ")", fontsize=10)
    fig.tight_layout()
    out = Path(a.csv).with_name(Path(a.csv).stem + "_accuracy.png")
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
