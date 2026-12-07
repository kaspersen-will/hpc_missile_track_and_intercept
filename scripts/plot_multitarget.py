#!/usr/bin/env python3
"""Targets within the deadline vs cores (slurm/multitarget.sh, src/pf_track_mt.c).

usage: python3 scripts/plot_multitarget.py results/multitarget_<id>.csv [more.csv ...]
                                           [--out results/multitarget_<ids>]
Pass the 1-node and the 2-node job's CSV together (either alone works).

Every CSV row is one run (label mt_<N>_n<nodes>_c<cores>_r<R>_<phase>). A run
PASSES when it ran all its frames (steps_done == steps) and >= 99% of them
finished within 100 ms. For each configuration (N, nodes, cores, R, phase):
    K_max  = the largest passing K
    K_fail = the smallest failing K above K_max (the bracket; '-' if the
             search stopped at KCAP / the memory cap)

Writes <out>_capacity.png  K_max vs cores, one panel per N; one line per
                           ranks-per-target split (R = 1: a target per rank,
                           ..., R = all ranks: one group), aligned impact phase
                           solid, staggered dashed; 2-node points hollow
       <out>_frames.png    p99 frame time vs K for every run at the largest
                           1-node core count, per N and split: how the load
                           reaches the deadline
       <out>_table.md      capacity per configuration with the bracket, p99 /
                           mean frame at K_max, group imbalance, comm share,
                           per-target RMSE / impact error at K_max, and the
                           best split per core count
Only the standard library + matplotlib.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same validated categorical slots and surfaces as plot_hybrid.py.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e24d8b"]
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
})
DEADLINE_MS = 100.0
LABEL = re.compile(r"^mt_(?P<size>[^_]+)_n(?P<nodes>\d+)_c(?P<cores>\d+)_r(?P<r>\d+)_(?P<phase>\w+)$")


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(paths):
    rows, used = [], []
    for p in paths:
        with open(p, newline="") as fh:
            rd = csv.DictReader(fh)
            if "ranks_per_target" not in (rd.fieldnames or []) or "ranks" not in rd.fieldnames:
                print(f"skipping {p}: not a pf_track_mt run CSV (per-target file?)")
                continue
            for r in rd:
                m = LABEL.match(r.get("label", ""))
                if not m:
                    continue
                r["_size"] = m["size"]
                r["_nodes"] = int(m["nodes"])
                r["_cores"] = int(m["cores"])
                r["_R"] = int(m["r"])
                r["_phase"] = m["phase"]
                r["_K"] = int(r["targets"])
                r["_ranks"] = int(r["ranks"])
                r["_pass"] = (int(r["steps_done"]) == int(r["steps"])
                              and f(r["deadline_frac"]) >= 0.99)
                r["_src"] = Path(p).name
                rows.append(r)
            used.append(Path(p).name)
    # allocation of each file: a 1-node configuration inside the 2-node job is
    # a same-allocation reference, kept apart from the 1-node job
    alloc = defaultdict(int)
    for r in rows:
        alloc[r["_src"]] = max(alloc[r["_src"]], r["_nodes"])
    for r in rows:
        r["_alloc"] = alloc[r["_src"]]
    return rows, used


def size_key(s):
    try:
        return float(s)
    except ValueError:
        return float("inf")


def capacity(rows):
    """config (size, nodes, cores, R, phase, alloc) -> dict(kmax, kfail, row_at_kmax, runs)"""
    by = defaultdict(list)
    for r in rows:
        by[(r["_size"], r["_nodes"], r["_cores"], r["_R"], r["_phase"], r["_alloc"])].append(r)
    out = {}
    for key, rs in by.items():
        ok = [r for r in rs if r["_pass"]]
        kmax = max((r["_K"] for r in ok), default=0)
        fails = [r["_K"] for r in rs if not r["_pass"] and r["_K"] > kmax]
        best = max((r for r in ok if r["_K"] == kmax), key=lambda r: f(r["deadline_frac"]),
                   default=None)
        out[key] = dict(kmax=kmax, kfail=min(fails) if fails else None, row=best,
                        runs=len(rs), ranks=rs[0]["_ranks"], groups=int(rs[0]["groups"]),
                        tpr=rs[0]["threads_per_rank"])
    return out


def r_name(R, ranks):
    if R == ranks:
        return "one group (R = all ranks)"
    if R == 1:
        return "R = 1 (one rank per target)"
    return f"R = {R} ranks per target"


def plot_capacity(cap, out):
    sizes = sorted({k[0] for k in cap}, key=size_key)
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.6 * len(sizes), 4.4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        keys = [k for k in cap if k[0] == size]
        # series: R value, with "all ranks" as its own series
        series = defaultdict(list)
        for k in keys:
            _, nodes, cores, R, phase, alloc = k
            name = "all" if R == cap[k]["ranks"] and R > 1 else str(R)
            series[(name, phase, nodes, alloc)].append((cores, cap[k]["kmax"], cap[k]["kfail"]))
        names = sorted({s[0] for s in series}, key=lambda n: (n == "all", int(n) if n != "all" else 0))
        color = {n: C[i % len(C)] for i, n in enumerate(names)}
        for (name, phase, nodes, alloc), pts in sorted(series.items()):
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ls = "-" if phase == "aligned" else "--"
            lab = ("one group (R = all ranks)" if name == "all" else
                   "R = 1 (one rank per target)" if name == "1" else f"R = {name}")
            if nodes == 1 and alloc > 1:
                ax.plot(xs, ys, ls, marker="D", ms=6, mfc="none", mew=1.4, color=color[name],
                        lw=0.8, label=f"{lab}, {phase}, 1 node of the 2-node job")
            elif nodes == 1:
                ax.plot(xs, ys, ls, marker="o", ms=5, color=color[name], lw=1.8,
                        label=f"{lab}, {phase}")
            else:
                ax.plot(xs, ys, ls, marker="s", ms=8, mfc="none", mew=1.6, color=color[name],
                        lw=0.8, label=f"{lab}, {phase}, 2 nodes")
        ax.set_xscale("log", base=2)
        allc = sorted({k[2] for k in keys})
        ax.set_xticks(allc)
        ax.set_xticklabels([str(c) for c in allc])
        ax.set_xlabel("cores (physical; 1 rank per core unless TPR > 1)")
        ax.set_ylabel("targets within the deadline (K_max)")
        ax.set_title(f"N = {size} particles per target", color=INK, fontsize=11, loc="left")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle(">= 99% of frames (all targets updated) within 100 ms", color=INK2,
                 fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{out}_capacity.png", dpi=150)
    plt.close(fig)


def plot_frames(rows, out):
    one = [r for r in rows if r["_nodes"] == 1 and r["_alloc"] == 1]
    if not one:
        return
    cmax = max(r["_cores"] for r in one)
    sel = [r for r in one if r["_cores"] == cmax]
    sizes = sorted({r["_size"] for r in sel}, key=size_key)
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.6 * len(sizes), 4.2), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        rs = [r for r in sel if r["_size"] == size]
        Rs = sorted({r["_R"] for r in rs})
        for i, R in enumerate(Rs):
            for phase, ls in (("aligned", "-"), ("staggered", "--")):
                pts = sorted((r["_K"], f(r["cycle_p99_ms"]), r["_pass"]) for r in rs
                             if r["_R"] == R and r["_phase"] == phase)
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=C[i % len(C)], lw=1.4,
                        label=f"{r_name(R, rs[0]['_ranks'])}, {phase}")
                ax.scatter([p[0] for p in pts if p[2]], [p[1] for p in pts if p[2]],
                           color=C[i % len(C)], s=22, zorder=3)
                ax.scatter([p[0] for p in pts if not p[2]], [p[1] for p in pts if not p[2]],
                           facecolors="none", edgecolors=C[i % len(C)], s=26, zorder=3)
        ax.axhline(DEADLINE_MS, color=INK2, lw=1, ls=":")
        ax.text(ax.get_xlim()[0], DEADLINE_MS * 1.04, " 100 ms", color=INK2, fontsize=8)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
        ax.set_xlabel("targets K")
        ax.set_ylabel("99th percentile frame time (ms)")
        ax.set_title(f"N = {size}, {cmax} cores on 1 node (filled = pass, hollow = fail)",
                     color=INK, fontsize=10, loc="left")
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{out}_frames.png", dpi=150)
    plt.close(fig)


def pct(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def table(rows, cap, out, srcs):
    L = ["# Multi-target capacity: targets within the 100 ms deadline", "",
         "Sources: " + ", ".join(f"`{s}`" for s in srcs) + ".", "",
         "A run passes when all its frames ran and >= 99% finished within 100 ms "
         "(a frame = every target's update; latency = max over rank groups). "
         "K_max = largest passing K, bracket = first failing K above it. "
         "Accuracy and timing columns are from the run at K_max.", "",
         "| N | alloc. | nodes | cores | ranks x thr | R | groups | phase | K_max | first fail | runs | "
         "frame mean / p99 (ms) | group imbal. | comm share | RMSE mean / max (m) | "
         "impact err mean / max (m) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(cap, key=lambda k: (size_key(k[0]), k[4], k[5], k[1], k[2], k[3])):
        size, nodes, cores, R, phase, alloc = key
        c = cap[key]
        r = c["row"]
        if r:
            tt = f(r["t_total"]) or 0
            comm = (f(r["t_comm_max"]) / tt) if tt else None
            extra = (f"{f(r['cycle_mean_ms']):.1f} / {f(r['cycle_p99_ms']):.1f} | "
                     f"{f(r['cycle_group_imbalance']):.2f} | {pct(comm)} | "
                     f"{f(r['rmse_pos_m']):.1f} / {f(r['rmse_pos_max_m']):.1f} | "
                     f"{f(r['impact_err_m']):.0f} / {f(r['impact_err_max_m']):.0f}")
        else:
            extra = "- | - | - | - | -"
        thr = c["tpr"]
        L.append(f"| {size} | {alloc}n job | {nodes} | {cores} | {c['ranks']}x{thr} | {R} | {c['groups']} | {phase} | "
                 f"**{c['kmax']}** | {c['kfail'] if c['kfail'] is not None else '-'} | {c['runs']} | {extra} |")
    L += ["", "## Best split per core count", "",
          "| N | phase | alloc. | nodes | cores | K_max | best R (groups) | K_max per core |",
          "|---|---|---|---|---|---|---|---|"]
    best = {}
    for key, c in cap.items():
        size, nodes, cores, R, phase, alloc = key
        k2 = (size, phase, alloc, nodes, cores)
        if k2 not in best or c["kmax"] > best[k2][0]:
            best[k2] = (c["kmax"], [f"{R} ({c['groups']})"])
        elif c["kmax"] == best[k2][0]:
            best[k2][1].append(f"{R} ({c['groups']})")
    for k2 in sorted(best, key=lambda k: (size_key(k[0]), k[1], k[2], k[3], k[4])):
        size, phase, alloc, nodes, cores = k2
        km, rs = best[k2]
        L.append(f"| {size} | {phase} | {alloc}n job | {nodes} | {cores} | {km} | {', '.join(rs)} | {km / cores:.2f} |")
    Path(f"{out}_table.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows, used = load(a.csv)
    if not rows:
        raise SystemExit("no mt_* rows in " + ", ".join(a.csv))
    out = a.out
    if not out:
        ids = [re.sub(r"^multitarget_|\.csv$", "", Path(p).name) for p in a.csv]
        out = str(Path(a.csv[0]).parent / ("multitarget_" + "_".join(ids)))
    cap = capacity(rows)
    plot_capacity(cap, out)
    plot_frames(rows, out)
    table(rows, cap, out, used)
    print(f"wrote {out}_capacity.png, {out}_frames.png, {out}_table.md")


if __name__ == "__main__":
    main()
