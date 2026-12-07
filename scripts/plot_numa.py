#!/usr/bin/env python3
"""O6 thread binding / NUMA: table + plot for slurm/numa_stream.sh.

usage: python3 scripts/plot_numa.py results/numa_<split job>.csv results/numa_<onesocket job>.csv \
           [--out results/numa_<j1>_<j2>] > results/numa_<j1>_<j2>_table.md

Uses the rows labelled bind_<N> (the sweep_* rows belong to stage_bandwidth.py).
One line per (job, configuration, N): median and [min, max] over repeats of
the total time, median stage times, cycle mean / max and the deadline
hit-rate (share of updates within 100 ms). threads A/B is the MEASURED
thread placement (OMP_DISPLAY_AFFINITY), alloc the cores Slurm gave per domain.
Then the pairwise comparisons the experiment was designed for.
Writes <out>_time.png (stage bars per configuration) and <out>_deadline.png.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

STAGES = [("t_predict", "predict", "#2a78d6"), ("t_weight", "weight", "#1baa7d"),
          ("t_resample", "resample", "#eb6834"), ("t_impact", "impact", "#9b59b6")]


def load(paths):
    g = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if not r["label"].startswith("bind_"):
                continue
            g[(r["job"], r["alloc"], r["config"], int(r["particles"]))].append(r)
    return g


def med(rows, k):
    return st.median(float(r[k]) for r in rows)


def fmt_n(n):
    e = len(str(n)) - 1
    return f"1e{e}" if n == 10 ** e else str(n)


def domains(ab):
    try:
        a, b = (int(x) for x in ab.split("/"))
        return "1 domain" if a == 0 or b == 0 else "2 domains"
    except ValueError:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    g = load(a.csv)
    if not g:
        raise SystemExit("no bind_* rows")
    sizes = sorted({k[3] for k in g})

    def order(k):
        job, alloc, cfg, n = k
        th = int("".join(c for c in cfg if c.isdigit()) or 0)
        return (n, -th, job, cfg)

    print("# O6: thread binding and NUMA placement (pf_track, OpenMP)\n")
    print("Median over repeats [min, max]. `alloc` = physical cores Slurm gave in NUMA domain "
          "A + B; `A/B` = measured threads per domain. Deadline = share of the 200 updates "
          "within 100 ms.\n")
    print("| N | job | alloc | config | bind | places | threads A/B | runs | t_total (s) | "
          "predict / weight / resample / impact (s) | cycle mean / max (ms) | deadline |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for k in sorted(g, key=order):
        rows = g[k]
        job, alloc, cfg, n = k
        tt = [float(r["t_total"]) for r in rows]
        dl = [float(r["deadline_frac"]) for r in rows]
        summ[k] = (st.median(tt), st.median(dl), rows[0]["threads_A_B"], int(rows[0]["threads"]))
        print(f"| {fmt_n(n)} | {job} | {alloc} | {cfg} | {rows[0]['proc_bind']} | {rows[0]['places']} | "
              f"{rows[0]['threads_A_B']} | {len(rows)} | {st.median(tt):.3f} [{min(tt):.3f}, {max(tt):.3f}] | "
              + " / ".join(f"{med(rows, s):.3f}" for s, _, _ in STAGES)
              + f" | {med(rows, 'cycle_mean_ms'):.1f} / {med(rows, 'cycle_max_ms'):.1f} | "
              f"{100 * st.median(dl):.0f}% [{100 * min(dl):.0f}, {100 * max(dl):.0f}] |")

    print("\n## Comparisons (ratio of median t_total; > 1 = the first is slower)\n")
    print("| N | comparison | first (s) | second (s) | ratio | deadline first / second |")
    print("|---|---|---|---|---|---|")

    def find(n, cfg_prefix, th, dom):
        c = [(k, v) for k, v in summ.items() if k[3] == n and k[2].startswith(cfg_prefix)
             and v[3] == th and (dom is None or domains(v[2]) == dom)]
        return c[0] if c else None

    for n in sizes:
        thr = sorted({v[3] for k, v in summ.items() if k[3] == n})
        hi = thr[-1] if thr else 32
        lo = thr[0] if thr else 16
        pairs = [
            (f"spread vs close, {lo} threads", ("spread", lo, None), ("close", lo, None)),
            (f"{lo} threads: 2 domains vs 1 domain (explicit places)", ("split", lo, "2 domains"), ("one", lo, "1 domain")),
            (f"{hi} threads: 2 domains vs 1 domain (separate allocations)", ("close", hi, "2 domains"), ("close", hi, "1 domain")),
            (f"spread vs close, {hi} threads (same cores: control)", ("spread", hi, None), ("close", hi, None)),
        ]
        for desc, f1, f2 in pairs:
            x, y = find(n, *f1), find(n, *f2)
            if not x or not y:
                continue
            (k1, v1), (k2, v2) = x, y
            print(f"| {fmt_n(n)} | {desc}: {k1[2]} ({v1[2]}) vs {k2[2]} ({v2[2]}) | {v1[0]:.3f} | "
                  f"{v2[0]:.3f} | {v1[0] / v2[0]:.3f} | {100 * v1[1]:.0f}% / {100 * v2[1]:.0f}% |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available: no plot)")
        return
    INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "legend.frameon": False,
    })
    out = Path(a.out) if a.out else Path(a.csv[0]).with_name(
        "numa_" + "_".join(Path(p).stem.split("_", 1)[1] for p in a.csv))

    nbars = max(sum(1 for k in g if k[3] == n) for n in sizes)
    fig, axes = plt.subplots(1, len(sizes), figsize=(max(5.2, 0.8 * nbars) * len(sizes), 4.6), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        ks = sorted((k for k in g if k[3] == n), key=order)
        x = range(len(ks))
        bottom = [0.0] * len(ks)
        for s, lbl, col in STAGES:
            v = [med(g[k], s) for k in ks]
            ax.bar(x, v, bottom=bottom, color=col, width=0.7, label=lbl)
            bottom = [b + vi for b, vi in zip(bottom, v)]
        tt = [[float(r["t_total"]) for r in g[k]] for k in ks]
        ax.errorbar(x, [st.median(t) for t in tt],
                    yerr=[[st.median(t) - min(t) for t in tt], [max(t) - st.median(t) for t in tt]],
                    fmt="none", ecolor=INK, capsize=3, lw=1)
        for i, k in enumerate(ks):
            ax.text(i, max(max(t) for t in tt) * 1.02, f"{100 * summ[k][1]:.0f}%",
                    ha="center", fontsize=7, color=INK2)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{k[2]}\nA/B {summ[k][2]}\nalloc {k[1]}" for k in ks], fontsize=7)
        ax.set_title(f"N = {fmt_n(n)} (labels: % updates within 100 ms)", fontsize=9)
        ax.set_ylabel("seconds: median per stage, whisker = total min-max")
        ax.set_ylim(top=max(max(t) for t in tt) * 1.12)
    axes[0][0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(f"{out}_time.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for n, mk in zip(sizes, "os^D"):
        ks = sorted((k for k in g if k[3] == n), key=order)
        ax.scatter([summ[k][0] for k in ks], [100 * summ[k][1] for k in ks], marker=mk, s=30,
                   label=f"N = {fmt_n(n)}", zorder=3)
        for k in ks:
            ax.annotate(f"{k[2]} {summ[k][2]}", (summ[k][0], 100 * summ[k][1]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points", color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("t_total, median (s)")
    ax.set_ylabel("updates within 100 ms (%)")
    ax.set_title("Deadline hit-rate vs run time per binding configuration", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}_deadline.png", dpi=150)
    print(f"\nwrote {out}_time.png, {out}_deadline.png")


if __name__ == "__main__":
    main()
