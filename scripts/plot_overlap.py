#!/usr/bin/env python3
"""Before/after figure + table for the communication optimisation
(pf_track_mpi --comm blocking | overlap, slurm/hybrid_overlap.sh).

usage: python3 scripts/plot_overlap.py results/hybrid_overlap_<id>.csv [more.csv ...]
                                       [--out results/hybrid_overlap_<ids>]
Pass the 2-node and the 1-node job's CSV together (either alone works).

Writes <out>.png  one row per allocation (2 nodes x 16, 1 node x 32), N = 1e6:
                  left   run time per layout, blocking / overlap / overlap without
                         progress calls, with the overlap speedup over blocking
                  right  time inside MPI calls (max over ranks = the critical
                         path's exposed communication); the dark tick marks the
                         rank that waited least (t_comm_min), i.e. roughly the
                         communication cost without waiting for slower ranks
       <out>_table.md  every size and layout: medians over repeats, speedup,
                  whether the speedup exceeds the run-to-run spread, per-stage
                  comm, RMSE / n_resample per mode
                  (correctness: the modes must agree within noise)

Labels are ovl_<N>_n<nodes>; the mode is the comm_mode column. Times are
medians over the repeats. Only the standard library + matplotlib.
"""
import argparse
import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same validated categorical slots and surfaces as plot_hybrid.py.
C = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
})
MODES = [("blocking", "blocking (before)"), ("overlap", "overlap (after)"),
         ("overlap_noprog", "overlap, no progress calls")]
DEADLINE_MS = 100.0


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def med(rows, key):
    v = [fnum(r.get(key)) for r in rows]
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def spread(rows):
    t = [float(r["t_total"]) for r in rows]
    return (max(t) - min(t)) / st.median(t) if len(t) > 1 else 0.0


def size_val(s):
    m = re.fullmatch(r"1e(\d+)", s)
    return 10 ** int(m.group(1)) if m else float(s)


def load(paths):
    """-> {(nodes, size, ranks, tpr): {mode: [rows]}}"""
    g = defaultdict(lambda: defaultdict(list))
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                m = re.fullmatch(r"ovl_([^_]+)_n(\d+)", r.get("label", ""))
                if not m or not r.get("comm_mode"):
                    continue
                k = (int(m.group(2)), m.group(1), int(r["ranks"]), int(r["threads_per_rank"]))
                g[k][r["comm_mode"]].append(r)
    return g


def layout(k):
    n, _, R, T = k
    return f"{R // n}+{R // n} x {T}" if n == 2 else f"{R}x{T}"


def keys_for(g, nodes, size):
    return sorted((k for k in g if k[0] == nodes and k[1] == size), key=lambda k: (k[2], -k[3]))


def figure(g, out):
    allocs = sorted({k[0] for k in g}, reverse=True)
    fig, axes = plt.subplots(len(allocs), 2, figsize=(11, 3.6 * len(allocs) + 0.5), squeeze=False)
    for row, n in enumerate(allocs):
        sizes = {k[1] for k in g if k[0] == n}
        size = "1e6" if "1e6" in sizes else max(sizes, key=size_val)
        ks = keys_for(g, n, size)
        cores = ks[0][2] * ks[0][3]
        modes = [m for m in MODES if any(m[0] in g[k] for k in ks)]
        w = 0.8 / len(modes)
        xs = range(len(ks))
        for col, (metric, ylabel) in enumerate([("t_total", "run time (s)"),
                                                ("t_comm_max", "time inside MPI, max over ranks (s)")]):
            ax = axes[row][col]
            for i, (m, name) in enumerate(modes):
                vals = [med(g[k].get(m, []), metric) for k in ks]
                pos = [x - 0.4 + w * (i + 0.5) for x in xs]
                ax.bar([p for p, v in zip(pos, vals) if v is not None],
                       [v for v in vals if v is not None], width=w - 0.03, color=C[i],
                       label=name, edgecolor=SURF, linewidth=1)
                if metric == "t_comm_max":
                    mins = [med(g[k].get(m, []), "t_comm_min") for k in ks]
                    ax.scatter([p for p, v in zip(pos, mins) if v is not None],
                               [v for v in mins if v is not None], marker="_", s=120,
                               color=INK, linewidths=2, zorder=3,
                               label="least-waiting rank (t_comm_min)" if i == 0 else None)
                if metric == "t_total" and m == "overlap":
                    for p, k, v in zip(pos, ks, vals):
                        b = med(g[k].get("blocking", []), "t_total")
                        if v and b:
                            ax.annotate(f"{b / v:.2f}x", (p, v), xytext=(0, 3),
                                        textcoords="offset points", ha="center",
                                        fontsize=8, color=INK2)
            ax.set_xticks(list(xs), [layout(k) for k in ks])
            ax.set_xlabel("ranks x threads per rank" + (" (per node)" if n == 2 else ""))
            ax.set_ylabel(ylabel)
            where = f"2 nodes x {cores // 2} cores" if n == 2 else f"1 node, {cores} cores"
            ax.set_title(f"{where}, N = {size}: " +
                         ("run time (label: blocking / overlap)" if col == 0 else "exposed communication"),
                         loc="left", fontsize=10)
            ax.margins(y=0.12)
    h, l = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9)
    fig.tight_layout(rect=(0, 0.06 if len(allocs) > 1 else 0.1, 1, 1))
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def table(g, out, srcs):
    L = ["# Communication optimisation: blocking vs overlap", "",
         "Sources: " + ", ".join(f"`{s}`" for s in srcs) + ".", "",
         "`pf_track_mpi --comm blocking` (before) vs `--comm overlap` (after; fused weight "
         "stage + Ialltoallv overlapped with the roughening moments and the self copy) vs "
         "`--comm overlap --progress none` (same, no MPI_Testall progress calls). Medians "
         "over repeats; speedup = blocking / overlap. Comm = time inside MPI calls, max over "
         "ranks; min = least-waiting rank. RMSE and n_resample must agree within noise.", ""]
    hdr = ("| nodes | N | layout | mode | runs | time (s) | speedup | beyond noise | spread | comm max / min (s) "
           "| comm weight max / min (s) | comm resample (s) | rebalance t_xchg (s) | worst update (ms) "
           "| in deadline | n_resample | RMSE (m) |")
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for n in sorted({k[0] for k in g}, reverse=True):
        for s in sorted({k[1] for k in g if k[0] == n}, key=size_val, reverse=True):
            for k in keys_for(g, n, s):
                b = med(g[k].get("blocking", []), "t_total")
                for m, _ in MODES:
                    rs = g[k].get(m)
                    if not rs:
                        continue
                    t = med(rs, "t_total")
                    sp, sig = "-", "-"
                    if b and t and m != "blocking":
                        sp = f"{b / t:.3f}x"
                        noise = max(spread(rs), spread(g[k]["blocking"]))
                        sig = "yes" if abs(b / t - 1) > noise else "no"
                    L.append(
                        f"| {n} | {s} | {layout(k)} | {m} | {len(rs)} | {t:.3f} | {sp} | {sig} | "
                        f"{100 * spread(rs):.0f}% | {med(rs, 't_comm_max'):.3f} / {med(rs, 't_comm_min'):.3f} | "
                        f"{med(rs, 't_comm_weight'):.3f} / {med(rs, 't_comm_weight_min'):.3f} | "
                        f"{med(rs, 't_comm_resample'):.3f} | {med(rs, 't_xchg'):.3f} | "
                        f"{med(rs, 'cycle_max_ms'):.1f} | {100 * med(rs, 'deadline_frac'):.0f}% | "
                        f"{med(rs, 'n_resample'):.0f} | {med(rs, 'rmse_pos_m'):.1f} |")
    L += ["", "beyond noise = |1 - speedup| is larger than the run-to-run spread "
          "((max - min) / median of t_total) of both modes for that layout.", ""]
    md = out.with_name(out.name + "_table.md")
    md.write_text("\n".join(L) + "\n")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    g = load(a.csv)
    if not g:
        raise SystemExit("no ovl_* rows with a comm_mode column in " + " ".join(a.csv))
    ids = "_".join(re.sub(r"^hybrid_overlap_", "", Path(p).stem) for p in a.csv)
    out = Path(a.out) if a.out else Path(a.csv[0]).parent / f"hybrid_overlap_{ids}"
    for p in (figure(g, out), table(g, out, a.csv)):
        if p:
            print("wrote", p)


if __name__ == "__main__":
    main()
