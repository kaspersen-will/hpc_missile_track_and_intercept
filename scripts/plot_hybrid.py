#!/usr/bin/env python3
"""Plots + markdown table for the hybrid MPI + OpenMP experiments.

usage: python3 scripts/plot_hybrid.py [--layouts results/hybrid_layouts_<id>.csv]
                                      [--scaling results/hybrid_scaling_<id>.csv]
                                      [--multinode results/hybrid_multinode_<id>.csv]
                                      [--out results/hybrid_<ids>]
Any subset of the three CSVs works; figures that need a missing CSV are skipped.

Writes <out>_layouts.png   ranks x threads at 32 cores: per-stage compute vs comm (stacked)
       <out>_strong.png    strong scaling: speedup and parallel efficiency vs cores
       <out>_weak.png      weak-scaling efficiency T(1)/T(c), with and without the
                           fixed-size impact stage
       <out>_comm.png      share of the run spent inside MPI calls vs cores
       <out>_karpflatt.png Karp-Flatt experimentally determined serial fraction
       <out>_deadline.png  share of updates within 100 ms, and worst update, vs cores
       <out>_table.md      all numbers behind the figures (medians of the repeats)

Conventions (see slurm/hybrid_*.sh): labels are <experiment>_<size>_n<nodes>;
times are medians over repeats; stage times and comm times are maxima over
ranks, so "compute" = stage time - comm time of that stage is approximate
(the two maxima may come from different ranks). Comm time includes waiting
at a collective for slower ranks (load imbalance), not only data transfer.
Only the Python standard library + matplotlib (3.7 on the cluster).
"""
import argparse
import csv
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Categorical slots 1-5 of the validated palette used by plot_baseline.py.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e24d8b"]
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
    "hatch.color": SURF, "hatch.linewidth": 1.2,
})
STAGES = [("t_predict", None, "Predict"), ("t_weight", "t_comm_weight", "Weight"),
          ("t_resample", "t_comm_resample", "Resample + roughen"),
          ("t_impact", "t_comm_impact", "Impact ensemble")]
DEADLINE_MS = 100.0
SERIES = {"omp": ("1 rank x c threads", C[0], "-"),
          "hybrid": ("hybrid (best layout)", C[1], "-"),
          "mpi": ("c ranks x 1 thread", C[2], "-"),
          "n1": ("1 node (2-node job)", C[1], "--"),
          "n2": ("2 nodes", C[3], "-")}


# ---------------------------------------------------------------- data -----
def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    """-> {(exp, size, nodes, ranks, tpr): [row, ...]}"""
    groups = defaultdict(list)
    if not path:
        return groups
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                exp, size, n = r["label"].split("_")
                nodes = int(n[1:])
            except ValueError:
                continue
            groups[(exp, size, nodes, int(r["ranks"]), int(r["threads_per_rank"]))].append(r)
    return groups


def med(rows, key):
    vals = [fnum(r.get(key)) for r in rows]
    vals = [v for v in vals if v is not None]
    return st.median(vals) if vals else None


def spread(rows):
    t = [float(r["t_total"]) for r in rows]
    return (max(t) - min(t)) / st.median(t) if len(t) > 1 else 0.0


def size_key(s):
    return float(s.replace("pc", "").replace("e", "e+")) if "e" in s else float(s.replace("pc", ""))


def cores(k):
    return k[3] * k[4] * 1  # ranks (total) x threads per rank


def layout(k):
    return f"{k[3]}x{k[4]}" if k[2] == 1 else f"{k[2]}n: {k[3]}x{k[4]}"


def guess_tpr(groups):
    """Threads per rank of the hybrid series = most common tpr>1 among ranks>1."""
    c = Counter(k[4] for k in groups if k[3] > 1 and k[4] > 1 and k[0] == "strong")
    return c.most_common(1)[0][0] if c else None


def series(groups, exp, size, nodes=1, tpr=None):
    """{name: {cores: key}} for one experiment/size: omp, hybrid, mpi."""
    keys = [k for k in groups if k[0] == exp and k[1] == size and k[2] == nodes]
    out = {"omp": {}, "mpi": {}, "hybrid": {}}
    for k in keys:
        c = cores(k)
        if k[3] == 1:
            out["omp"][c] = k
        if k[4] == 1:
            out["mpi"][c] = k
        if tpr and tpr > 1 and (k[4] == tpr or (k[3] == 1 and c < tpr)):
            out["hybrid"][c] = k
    if not tpr or tpr == 1 or out["hybrid"] == out["omp"]:
        out.pop("hybrid")    # identical to another series
    return {n: s for n, s in out.items() if len(s) > 1}


def node_series(groups, exp, size):
    """multinode job: one config per (nodes, cores)."""
    out = {}
    for n in (1, 2):
        s = {cores(k): k for k in groups if k[0] == exp and k[1] == size and k[2] == n}
        if s:
            out[f"n{n}"] = s
    return out


def karp_flatt(speedup, p):
    return (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else None


# ---------------------------------------------------------------- plotting --
def core_axis(ax, cs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(cs)
    ax.set_xticklabels([str(c) for c in cs])
    ax.minorticks_off()
    ax.set_xlabel("Physical cores")


def line(ax, xs, ys, name, **kw):
    label, color, ls = SERIES.get(name, (name, INK2, "-"))
    ax.plot(xs, ys, lw=2, ls=ls, marker="o", ms=7, color=color, mec=SURF, mew=2,
            label=kw.pop("label", label), **kw)


def legend_below(fig, ax, ncol=4):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def all_series(sc, mn, exp, size, tpr):
    """[(name, {cores: key}, groups, T(1) key)]: the 1-node scaling series and
    the two multinode series. T(1) is the 1 node, 1 rank x 1 thread run of the
    SAME job (the 2-node series has no 1-core point of its own)."""
    out = []
    for g, ser in ((sc, series(sc, exp, size, 1, tpr)), (mn, node_series(mn, exp, size))):
        base = (exp, size, 1, 1, 1)
        base = base if base in g else None
        out += [(n, s, g, base) for n, s in ser.items()]
    return out


def plot_layouts(lay, out):
    sizes = sorted({k[1] for k in lay if k[0] == "layout"}, key=size_key, reverse=True)
    if not sizes:
        return None
    fig, axes = plt.subplots(1, len(sizes), figsize=(6.4 * len(sizes), 4.6), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        keys = sorted((k for k in lay if k[1] == size and k[0] in ("layout", "omp")),
                      key=lambda k: (k[0] != "omp", k[3]))
        names = ["OpenMP\nbinary" if k[0] == "omp" else f"{k[3]}x{k[4]}" for k in keys]
        x = range(len(keys))
        bottom = [0.0] * len(keys)
        for i, (tk, ck, name) in enumerate(STAGES):
            tot = [med(lay[k], tk) or 0.0 for k in keys]
            comm = [(med(lay[k], ck) or 0.0) if ck else 0.0 for k in keys]
            comp = [max(t - c, 0.0) for t, c in zip(tot, comm)]
            ax.bar(x, comp, 0.7, bottom=bottom, color=C[i], edgecolor=SURF, lw=1)
            bottom = [b + v for b, v in zip(bottom, comp)]
            if any(comm):
                ax.bar(x, comm, 0.7, bottom=bottom, color=C[i], alpha=0.55,
                       hatch="////", edgecolor=SURF, lw=1)
                bottom = [b + v for b, v in zip(bottom, comm)]
        for xi, k in zip(x, keys):
            ax.annotate(f"{med(lay[k], 't_total'):.2f} s", (xi, bottom[xi]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_ylim(0, max(bottom) * 1.12)   # room for the totals
        ax.set_xticks(list(x))
        ax.set_xticklabels(names)
        ax.set_xlabel("MPI ranks x OpenMP threads per rank")
        ax.set_ylabel("Time per run (s), median")
        ax.set_title(f"{keys[0][3] * keys[0][4]} cores, N = {size}", loc="left")
        ax.grid(axis="x", visible=False)
    handles = [Patch(color=C[i], label=n) for i, (_, _, n) in enumerate(STAGES)]
    handles.append(Patch(facecolor=INK2, alpha=0.55, hatch="////", edgecolor=SURF,
                         label="hatched: inside MPI calls (incl. waiting)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{out}_layouts.png", dpi=160)
    return f"{out}_layouts.png"


def plot_strong(sc, mn, tpr, out):
    sizes = sorted({k[1] for g in (sc, mn) for k in g if k[0] == "strong"}, key=size_key, reverse=True)
    if not sizes:
        return []
    files = []
    # speedup + efficiency, one row per size
    fig, axes = plt.subplots(len(sizes), 2, figsize=(11, 3.9 * len(sizes)), squeeze=False)
    for row, size in zip(axes, sizes):
        allc = set()
        for name, s, g, base_key in all_series(sc, mn, "strong", size, tpr):
            if not base_key:
                continue
            t1 = med(g[base_key], "t_total")
            cs = sorted(s)
            sp = [t1 / med(g[s[c]], "t_total") for c in cs]
            line(row[0], cs, sp, name)
            line(row[1], cs, [v / c for v, c in zip(sp, cs)], name)
            allc |= set(cs)
        cs = sorted(allc)
        row[0].plot(cs, cs, ls=":", lw=1.2, color=INK2, label="ideal")
        row[1].axhline(1.0, ls=":", lw=1.2, color=INK2)
        for ax in row:
            core_axis(ax, cs)
        row[0].set_yscale("log", base=2)
        row[0].set_yticks(cs)
        row[0].set_yticklabels([str(c) for c in cs])
        row[0].set_ylabel("Speedup vs 1 core")
        row[1].set_ylabel("Parallel efficiency")
        row[1].set_ylim(0, 1.1)
        row[0].set_title(f"Strong scaling, N = {size}", loc="left")
        row[1].set_title(f"Efficiency = speedup / cores, N = {size}", loc="left")
    legend_below(fig, axes[0][0], ncol=6)
    fig.tight_layout(rect=(0, 0.06 / len(sizes), 1, 1))
    fig.savefig(f"{out}_strong.png", dpi=160)
    files.append(f"{out}_strong.png")

    # comm share and Karp-Flatt
    for what, ylabel, fname in (("comm", "Time inside MPI calls / total", "comm"),
                                ("kf", "Karp-Flatt serial fraction e", "karpflatt")):
        fig, axes = plt.subplots(1, len(sizes), figsize=(5.6 * len(sizes), 4.2), squeeze=False)
        for ax, size in zip(axes[0], sizes):
            allc = set()
            for name, s, g, base_key in all_series(sc, mn, "strong", size, tpr):
                cs = sorted(s)
                if what == "comm":
                    ys = [(med(g[s[c]], "t_comm_max") or 0) / med(g[s[c]], "t_total") for c in cs]
                else:
                    if not base_key:
                        continue
                    t1 = med(g[base_key], "t_total")
                    cs = [c for c in cs if c > 1]
                    ys = [karp_flatt(t1 / med(g[s[c]], "t_total"), c) for c in cs]
                if cs:
                    line(ax, cs, ys, name)
                    allc |= set(cs)
            core_axis(ax, sorted(allc))
            ax.set_ylabel(ylabel)
            ax.axhline(0, color=INK2, lw=0.8)
            if what == "comm":
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_title(f"N = {size}", loc="left")
        legend_below(fig, axes[0][0], ncol=5)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(f"{out}_{fname}.png", dpi=160)
        files.append(f"{out}_{fname}.png")
    return files


def plot_weak(sc, mn, tpr, out):
    sizes = sorted({k[1] for g in (sc, mn) for k in g if k[0] == "weak"})
    if not sizes:
        return None
    size = sizes[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), squeeze=False)
    allc, ymax = set(), 1.15
    for name, s, g, base in all_series(sc, mn, "weak", size, tpr):
        if not base:
            continue
        cs = sorted(s)
        t1 = med(g[base], "t_total")
        i1 = t1 - med(g[base], "t_impact")
        e = [t1 / med(g[s[c]], "t_total") for c in cs]
        ei = [i1 / (med(g[s[c]], "t_total") - med(g[s[c]], "t_impact")) for c in cs]
        line(axes[0][0], cs, e, name)
        line(axes[0][1], cs, ei, name)
        ymax = max(ymax, 1.05 * max(e + ei))
        allc |= set(cs)
    for ax, t in zip(axes[0], ("whole run", "excl. impact ensemble")):
        core_axis(ax, sorted(allc))
        ax.axhline(1.0, ls=":", lw=1.2, color=INK2)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Weak efficiency T(1) / T(c)")
        ax.set_title(f"{size.replace('pc', '')} particles per core, {t}", loc="left")
    legend_below(fig, axes[0][0], ncol=5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{out}_weak.png", dpi=160)
    return f"{out}_weak.png"


def deadline_points(sc, mn, tpr):
    """[(size, series-name, {cores: (groups, key)})] for the hybrid layout."""
    pts = []
    sizes = sorted({k[1] for g in (sc, mn) for k in g if k[0] in ("strong", "deadline")}, key=size_key)
    for size in sizes:
        s1 = {}
        for exp in ("strong", "deadline"):
            ser = series(sc, exp, size, 1, tpr)
            pick = ser.get("hybrid") or ser.get("omp") or {}
            for c, k in pick.items():
                s1.setdefault(c, (sc, k))
            if exp == "deadline" and not pick:   # only two core counts: series() drops them
                for k in sc:
                    if k[0] == exp and k[1] == size and (k[4] == tpr or (k[3] == 1 and k[4] < (tpr or 0))):
                        s1.setdefault(cores(k), (sc, k))
        if s1:
            pts.append((size, "1 node", s1))
        n2 = node_series(mn, "strong", size).get("n2")
        if n2:
            pts.append((size, "2 nodes", {c: (mn, k) for c, k in n2.items()}))
    return pts


def plot_deadline(sc, mn, tpr, out):
    pts = deadline_points(sc, mn, tpr)
    if not pts:
        return None
    sizes = sorted({p[0] for p in pts}, key=size_key)
    color = {s: C[i % len(C)] for i, s in enumerate(sizes)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), squeeze=False)
    allc = set()
    for size, where, s in pts:
        cs = sorted(s)
        kw = dict(lw=2, marker="o", ms=7, mec=SURF, mew=2, color=color[size],
                  ls="--" if where == "2 nodes" else "-", label=f"N = {size}, {where}")
        axes[0][0].plot(cs, [med(s[c][0][s[c][1]], "deadline_frac") for c in cs], **kw)
        axes[0][1].plot(cs, [med(s[c][0][s[c][1]], "cycle_max_ms") for c in cs], **kw)
        allc |= set(cs)
    cs = sorted(allc)
    for ax in axes[0]:
        core_axis(ax, cs)
    axes[0][0].set_ylim(0, 1.05)
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0][0].set_ylabel("Updates within 100 ms")
    axes[0][0].set_title("Deadline hit-rate (hybrid layout)", loc="left")
    axes[0][1].axhline(DEADLINE_MS, color=INK, lw=1)
    axes[0][1].annotate("100 ms deadline", (cs[-1], DEADLINE_MS), xytext=(0, 4),
                        textcoords="offset points", ha="right")
    axes[0][1].set_yscale("log")
    axes[0][1].yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    axes[0][1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0][1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0][1].set_ylabel("Worst update (ms, max over ranks)")
    axes[0][1].set_title("Worst update latency", loc="left")
    legend_below(fig, axes[0][0], ncol=3)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(f"{out}_deadline.png", dpi=160)
    return f"{out}_deadline.png"


# ---------------------------------------------------------------- table ----
def pct(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def table(lay, sc, mn, tpr, sources):
    L = ["# Hybrid MPI + OpenMP results", "",
         "Sources: " + ", ".join(f"`{s}`" for s in sources if s) + ".",
         "Medians over repeats. Stage and comm times are maxima over ranks; comm time "
         "includes waiting at collectives for slower ranks. "
         f"Hybrid layout: {tpr} threads per rank." if tpr else "", ""]
    allg = [g for g in (lay, sc, mn) if g]
    worst = max((spread(rs), k) for g in allg for k, rs in g.items())
    resid = max(abs(sum(med(rs, s) for s, _, _ in STAGES) - med(rs, "t_total")) / med(rs, "t_total")
                for g in allg for rs in g.values())
    L += [f"Max run-to-run spread of t_total: {100 * worst[0]:.1f}% ({worst[1][0]} {worst[1][1]} "
          f"{layout(worst[1])}). Stage timers sum to t_total within {100 * resid:.1f}%.", ""]

    if lay:
        L += ["## Layouts at fixed cores", "",
              "| N | layout | time (s) | vs OpenMP binary | comm share | comm weight / resample / impact (s) "
              "| rebalance t_xchg (s) | moved / resample | imbalance | worst update (ms) | in deadline | RMSE (m) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for size in sorted({k[1] for k in lay}, key=size_key, reverse=True):
            ref = [k for k in lay if k[0] == "omp" and k[1] == size]
            tref = med(lay[ref[0]], "t_total") if ref else None
            for k in sorted((k for k in lay if k[1] == size), key=lambda k: (k[0] != "omp", k[3])):
                rs = lay[k]; t = med(rs, "t_total")
                mpi = k[0] != "omp"
                L.append(
                    f"| {size} | {'OpenMP binary ' if not mpi else ''}{k[3]}x{k[4]} | {t:.3f} | "
                    f"{(tref / t if tref else 0):.2f}x | {pct(med(rs, 't_comm_max') / t) if mpi else '-'} | "
                    + (f"{med(rs, 't_comm_weight'):.3f} / {med(rs, 't_comm_resample'):.3f} / {med(rs, 't_comm_impact'):.3f} | "
                       f"{med(rs, 't_xchg'):.3f} | {pct(med(rs, 'xchg_frac'))} | {med(rs, 't_compute_imbalance'):.3f} | "
                       if mpi else "- | - | - | - | ")
                    + f"{med(rs, 'cycle_max_ms'):.1f} | {pct(med(rs, 'deadline_frac'))} | {med(rs, 'rmse_pos_m'):.1f} |")
        L.append("")

    for exp, title in (("strong", "Strong scaling"), ("weak", "Weak scaling")):
        sizes = sorted({k[1] for g in (sc, mn) for k in g if k[0] == exp}, key=size_key, reverse=True)
        if not sizes:
            continue
        L += [f"## {title}", "",
              "| N | series | cores | layout | time (s) | "
              + ("speedup | efficiency | Karp-Flatt e" if exp == "strong" else "particles | weak eff. | weak eff. w/o impact")
              + " | comm share | worst update (ms) | in deadline |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for size in sizes:
            for name, s, g, base in all_series(sc, mn, exp, size, tpr):
                t1 = med(g[base], "t_total") if base else None
                for c in sorted(s):
                    rs = g[s[c]]; t = med(rs, "t_total")
                    if exp == "strong":
                        sp = t1 / t if t1 else None
                        kf = karp_flatt(sp, c) if sp else None
                        mid = (f"{sp:.2f} | {sp / c:.0%} | " if sp else "- | - | ") + (f"{kf:.3f}" if kf is not None else "-")
                    else:
                        i1 = t1 - med(g[base], "t_impact") if base else None
                        mid = (f"{int(med(rs, 'particles'))} | " + (f"{t1 / t:.0%} | {i1 / (t - med(rs, 't_impact')):.0%}" if t1 else "- | -"))
                    L.append(f"| {size} | {SERIES[name][0]} | {c} | {layout(s[c])} | {t:.3f} | {mid} | "
                             f"{pct((med(rs, 't_comm_max') or 0) / t)} | {med(rs, 'cycle_max_ms'):.1f} | "
                             f"{pct(med(rs, 'deadline_frac'))} |")
        L.append("")

    dl = sorted((k for k in sc if k[0] == "deadline"), key=lambda k: (size_key(k[1]), cores(k), k[3]))
    if dl:
        L += ["## Deadline stress size", "", "| N | cores | layout | time (s) | worst update (ms) | in deadline | comm share |",
              "|---|---|---|---|---|---|---|"]
        for k in dl:
            rs = sc[k]; t = med(rs, "t_total")
            L.append(f"| {k[1]} | {cores(k)} | {layout(k)} | {t:.3f} | {med(rs, 'cycle_max_ms'):.1f} | "
                     f"{pct(med(rs, 'deadline_frac'))} | {pct((med(rs, 't_comm_max') or 0) / t)} |")
        L.append("")

    mk = sorted((k for k in mn if k[0] in ("samecores", "wide")), key=lambda k: (k[0], size_key(k[1]), k[2], k[3]))
    if mk:
        L += ["## One node vs two nodes (same allocation)", "",
              "| experiment | N | nodes | layout | cores | time (s) | comm share | rebalance t_xchg (s) | comm weight / resample / impact (s) | in deadline |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in mk:
            rs = mn[k]; t = med(rs, "t_total")
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3] // k[2]}+{k[3] // k[2]} ranks x {k[4]}"
                     if k[2] == 2 else f"| {k[0]} | {k[1]} | 1 | {k[3]}x{k[4]}")
            L[-1] += (f" | {cores(k)} | {t:.3f} | {pct(med(rs, 't_comm_max') / t)} | {med(rs, 't_xchg'):.3f} | "
                      f"{med(rs, 't_comm_weight'):.3f} / {med(rs, 't_comm_resample'):.3f} / {med(rs, 't_comm_impact'):.3f} | "
                      f"{pct(med(rs, 'deadline_frac'))} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layouts")
    ap.add_argument("--scaling")
    ap.add_argument("--multinode")
    ap.add_argument("--out", help="output prefix (default: results dir of the first CSV + hybrid_<job ids>)")
    a = ap.parse_args()
    srcs = [a.layouts, a.scaling, a.multinode]
    if not any(srcs):
        ap.error("give at least one CSV")
    out = a.out or str(Path(next(s for s in srcs if s)).parent /
                       ("hybrid_" + "_".join(Path(s).stem.rsplit("_", 1)[-1] for s in srcs if s)))
    lay, sc, mn = load(a.layouts), load(a.scaling), load(a.multinode)
    tpr = guess_tpr(sc) or guess_tpr(mn)

    files = [plot_layouts(lay, out)] if lay else []
    files += plot_strong(sc, mn, tpr, out)
    files += [plot_weak(sc, mn, tpr, out), plot_deadline(sc, mn, tpr, out)]
    Path(f"{out}_table.md").write_text(table(lay, sc, mn, tpr, srcs) + "\n")
    files.append(f"{out}_table.md")
    print("wrote " + ", ".join(f for f in files if f))


if __name__ == "__main__":
    main()
