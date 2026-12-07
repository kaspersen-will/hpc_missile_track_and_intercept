#!/usr/bin/env python3
"""Per-stage achieved memory bandwidth of pf_track vs STREAM (T6).

usage: python3 scripts/stage_bandwidth.py --stream results/stream_<job>.csv [...] \
           --runs results/numa_<job>.csv [...] [--out results/bandwidth_<jobs>] \
           > results/bandwidth_<jobs>_table.md

--runs takes numa_<job>.csv (rows labelled sweep_* / bind_*; spread* configs
are skipped because close* covers the same cores) or any plain pf_track CSV
(e.g. results/opt_resample_37988.csv; then threads_A_B is unknown and the
STREAM reference is the one-domain curve).

Byte model (per particle; State = 6 doubles = 48 B, weights 8 B). Counts every
array the stage's loops touch, once per loop, plus write-allocate (WA: a
store to a line that is not in cache first reads it) for arrays that are only
written. It assumes nothing stays in cache between loops, so it is an UPPER
bound on DRAM traffic. At N = 1e6 the particle array (48 MB) partly fits in
the L3 of the 2-4 CCDs the job runs on (32 MiB each), so achieved "bandwidth"
there may be L3 traffic; N = 1e7 (480 MB) is the clean DRAM case.
STREAM reports bytes WITHOUT write-allocate (Triad = 24 B per element, real
traffic 32 B), so % of STREAM is a conservative (high) estimate.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

# stage -> (bytes per particle per event, breakdown, libm calls per particle, events)
#   events: "steps" = every update, "n_resample" = only updates that resample
MODEL = {
    "predict": (96, "p read 48 + p write 48 (in place)",
                "4 exp + 4 sqrt (RK4) + 3 x (log+sqrt+cos) noise = 17", "steps"),
    "weight": (160, "loop1 p 48 + w 8 + logw 8+8WA = 72; loop2 logw 8 + w 8+8WA = 24; "
                    "loop3 w 8+8 + p 48 = 64",
               "R x (2 sqrt + 2 atan2) + log + exp = 14 at R=3", "steps"),
    "resample": (344, "cdf: w 8+8, cdf 8+8WA = 32; walk: cdf 8 + p 48 + pnew 48+48WA = 152; "
                      "w reset 8+8WA = 16; moments p 48; roughening p 48+48 = 96",
                 "6 x (log+sqrt+cos) roughening = 18", "n_resample"),
}
TCOL = {"predict": "t_predict", "weight": "t_weight", "resample": "t_resample"}


def gbs(mbps):
    return mbps / 1000.0  # STREAM's MB = 1e6 B


def load_stream(paths):
    """-> {(layout, threads): median Triad GB/s}, plus all kernels for the plot."""
    tri, allk = defaultdict(list), defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if r.get("validated", "yes") != "yes":
                continue
            k = (r["layout"], int(r["threads"]))
            allk[(r["kernel"],) + k].append(gbs(float(r["best_MBps"])))
            if r["kernel"] == "Triad":
                tri[k].append(gbs(float(r["best_MBps"])))
    return {k: st.median(v) for k, v in tri.items()}, {k: st.median(v) for k, v in allk.items()}


def load_runs(paths):
    g = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            cfg = r.get("config", r["label"])
            if cfg.startswith("spread"):
                continue
            ab = r.get("threads_A_B", "?")
            g[(Path(p).stem, r.get("alloc", "?"), cfg, int(r["threads"]), ab,
               int(r["particles"]))].append(r)
    return g


def layout_of(ab):
    try:
        a, b = (int(x) for x in ab.split("/"))
    except ValueError:
        return None  # placement not measured (plain pf_track CSV): no STREAM reference
    return "one" if a == 0 or b == 0 else "both"


def fmt_n(n):
    e = len(str(n)) - 1
    return f"1e{e}" if n == 10 ** e else str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", nargs="*", default=[])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="prefix for the plot (default: next to first --runs)")
    a = ap.parse_args()
    triad, allk = load_stream(a.stream)
    runs = load_runs(a.runs)

    print("# Per-stage memory bandwidth vs STREAM\n")
    if triad:
        print("## STREAM Triad (GB/s, best of 10, median over jobs)\n")
        ts = sorted({t for _, t in triad})
        print("| threads | " + " | ".join(str(t) for t in ts) + " |")
        print("|---|" + "---|" * len(ts))
        for lay, desc in (("one", "one NUMA domain"), ("both", "split over both domains")):
            print(f"| {desc} | " + " | ".join(f"{triad[(lay, t)]:.0f}" if (lay, t) in triad else "-"
                                             for t in ts) + " |")
        print()
    print("## Byte model\n")
    print("| stage | bytes / particle / event | breakdown | libm calls / particle | events |")
    print("|---|---|---|---|---|")
    for s, (b, why, libm, ev) in MODEL.items():
        print(f"| {s} | {b} | {why} | {libm} | {'N x steps' if ev == 'steps' else 'N x n_resample'} |")
    print("\nImpact ensemble: 2000 samples x several hundred RK4 steps each (from ~50 km to the ground at DT 0.1 s), 48 B read per sample: "
          "compute-bound by construction, not in the table.\n")

    # bytes moved per run: depends only on N and the number of events
    print("## Bytes moved per run (GB = bytes/particle x N x events / 1e9)\n")
    print("| N | steps | resamples (median) | predict GB | weight GB | resample GB |")
    print("|---|---|---|---|---|---|")
    seen = set()
    for (_, _, _, _, _, n), rows in sorted(runs.items(), key=lambda kv: kv[0][5]):
        steps = st.median(float(r["steps"]) for r in rows)
        nres = st.median(float(r["n_resample"]) for r in rows)
        if (n, steps, nres) in seen:
            continue
        seen.add((n, steps, nres))
        gb = [MODEL[s][0] * n * (steps if MODEL[s][3] == "steps" else nres) / 1e9 for s in MODEL]
        print(f"| {fmt_n(n)} | {steps:.0f} | {nres:.0f} | " +
              " | ".join(f"{MODEL[s][0]} x {fmt_n(n)} x {(steps if MODEL[s][3] == 'steps' else nres):.0f} = {g:.1f}"
                         for s, g in zip(MODEL, gb)) + " |")

    print("\n## Achieved bandwidth per stage (median over repeats)\n")
    print("Each stage cell: stage time (s) -> GB moved / time (GB/s) -> % of STREAM Triad at the "
          "same thread count and the same number of NUMA domains. The last column is the "
          "stage time per particle and update on one core (stage time x threads / (N x events)), "
          "to compare with ~10-40 ns per libm call. threads (A/B) is the measured placement.\n")
    print("| run | N | threads (A/B) | STREAM GB/s | predict | weight | resample | "
          "core-ns / particle (P / W / R) | verdict (P / W / R) |")
    print("|---|---|---|---|---|---|---|---|---|")
    pts = []
    for (src, alloc, cfg, th, ab, n), rows in sorted(runs.items(), key=lambda kv: (kv[0][5], kv[0][3], kv[0][0], kv[0][2])):
        lay = layout_of(ab)
        ref = triad.get((lay, th)) if lay else None
        cells, nss, verd = [], [], []
        for s, (b, _, _, ev) in MODEL.items():
            t = st.median(float(r[TCOL[s]]) for r in rows)
            nev = st.median(float(r[ev]) for r in rows)
            if t <= 0 or nev == 0:
                cells.append("-"); nss.append("-"); verd.append("-")
                continue
            gb = b * n * nev / 1e9
            bw = gb / t
            pct = 100 * bw / ref if ref else None
            cells.append(f"{t:.3f} s -> {bw:.1f} GB/s" + (f" ({pct:.0f}%)" if pct is not None else ""))
            nss.append(f"{t * th / (n * nev) * 1e9:.0f}")
            verd.append("-" if pct is None else "compute" if pct < 25 else "mixed" if pct < 60 else "BW")
            pts.append((s, lay or "one", th, n, bw))
        print(f"| {src}:{cfg} ({alloc}) | {fmt_n(n)} | {th} ({ab}) | {f'{ref:.0f}' if ref else '-'} | "
              + " | ".join(cells) + f" | {' / '.join(nss)} | {' / '.join(verd)} |")
    print("\nVerdict: compute = below 25% of STREAM (more bandwidth would not help; the time "
          "goes into the libm calls of the byte-model table), mixed = 25-60%, BW = above 60% "
          "(bandwidth-bound). '-' = no STREAM run at that thread count / placement.")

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
        "font.size": 10, "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for lay, col, desc in (("one", "#2a78d6", "STREAM Triad, one domain"),
                           ("both", "#1baa7d", "STREAM Triad, both domains")):
        xs = sorted(t for (l, t) in triad if l == lay)
        if xs:
            ax.plot(xs, [triad[(lay, t)] for t in xs], "-o", color=col, label=desc, lw=2, ms=4)
        xs = sorted(t for (k, l, t) in allk if l == lay and k == "Copy")
        if xs:
            ax.plot(xs, [allk[("Copy", lay, t)] for t in xs], ":", color=col, lw=1, label=f"Copy, {lay}")
    mk = {"predict": "s", "weight": "^", "resample": "D"}
    sc = {"predict": "#eb6834", "weight": "#9b59b6", "resample": "#c9a227"}
    for s in MODEL:
        for big in (False, True):
            p = [(th, bw) for (ss, lay, th, n, bw) in pts if ss == s and (n >= 10 ** 7) == big]
            if p:
                ax.scatter(*zip(*p), marker=mk[s], s=36 if big else 18, color=sc[s],
                           facecolors=sc[s] if big else "none", zorder=4,
                           label=f"pf_track {s}, N {'>= 1e7' if big else '< 1e7'}")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yscale("log")
    ax.set_xlabel("threads (one per physical core)")
    ax.set_ylabel("GB/s")
    ax.set_title("Achieved bandwidth per stage vs STREAM", fontsize=11)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    out = Path(a.out) if a.out else Path(a.runs[0]).with_name("bandwidth_" + Path(a.runs[0]).stem.split("_", 1)[-1])
    out = out.with_name(out.name + "_stream.png")
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
