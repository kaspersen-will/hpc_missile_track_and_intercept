#!/usr/bin/env python3
"""Plots + table for the GPU experiment (slurm/gpu_cuda.sh).

usage: python3 scripts/plot_gpu.py GPU_CSV [GPU_CSV ...]
                                   [--cpu CPU_CSV ...] [--out PREFIX]

  GPU_CSV   results/gpu_cuda_<node>_<job>.csv; pass one per GPU node to put
            haskell and julia on the same figures.
  --cpu     CPU reference CSV(s); default results/opt_resample_37988.csv.
            Rows with threads == 32 and resample_mode == parallel are the
            "CPU, 32 cores" curve (median over repeats per N). Add a CSV with
            more particle counts (e.g. from slurm/cpu_breakeven.sh) to cover
            the small-N end of the break-even.
  --out     output prefix (default: the first GPU CSV without .csv)

Writes  <prefix>_time.png      time vs N, GPU series vs CPU 32 cores; speedup
        <prefix>_transfer.png  transfer share of device time / wall time
        <prefix>_stages.png    per-stage split of the update (100 % bars)
        <prefix>_deadline.png  deadline hit-rate and update latency vs N
and prints a markdown table, the break-even estimate and the FP32 vs FP64
accuracy comparison.

Series = (device, precision, transfer) from the CSV columns; medians over
repeats. Break-even = where the GPU and CPU time curves cross, by linear
interpolation in log N / log t between measured points (never extrapolated).

matplotlib 3.7 + standard library only.
"""
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Palette (same surfaces / inks as scripts/compare_resample.py). Categorical
# hues in fixed order, one per GPU device; CPU is the neutral ink.
DEVICE_COLORS = ["#257de0", "#f47230", "#00b894"]
CPU_COLOR = "#1f1f1e"
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
STAGE_COLORS = {  # stage = identity -> categorical slots in order
    "predict": "#257de0", "weight": "#f47230", "resample": "#00b894",
    "impact": "#f2a600", "copies": "#ee7fac", "host / launch": "#b9b7b0"}
STYLE = {("fp64", "resident"): ("-", "o"), ("fp32", "resident"): ("--", "s"),
         ("fp64", "step"): (":", "^"), ("fp32", "step"): ("-.", "v")}
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})
CPU_BACKENDS = {"", "pf_track", "cpu-omp"}
DEADLINE_MS = 100.0


def fnum(r, k, default=float("nan")):
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None) else default
    except ValueError:
        return default


def short_device(dev):
    d = dev.replace("NVIDIA ", "").replace(" Generation", "")
    return d if len(d) <= 34 else d[:33] + "…"


def load_gpu(paths):
    series = defaultdict(lambda: defaultdict(list))   # (dev, prec, transfer) -> N -> rows
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                if (r.get("backend") or "") in CPU_BACKENDS or r["label"] in ("nsys", "nsys_step"):
                    continue
                if r["label"].startswith("check_"):
                    continue
                key = (r["device"], r["precision"], r["transfer"])
                series[key][int(r["particles"])].append(r)
    return series


def load_cpu(paths, threads=32):
    by_n = defaultdict(list)
    for p in paths:
        if not Path(p).exists():
            print(f"note: CPU reference {p} not found, skipped", file=sys.stderr)
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                if (r.get("backend") or "") not in CPU_BACKENDS:
                    continue
                if int(r["threads"]) != threads or r.get("resample_mode") != "parallel":
                    continue
                by_n[int(r["particles"])].append(r)
    return by_n


def med(rows, key):
    vals = [fnum(r, key) for r in rows]
    vals = [v for v in vals if not math.isnan(v)]
    return st.median(vals) if vals else float("nan")


def derived(rows):
    """Median per-run quantities for one (series, N)."""
    out = {k: med(rows, k) for k in (
        "t_total", "t_predict", "t_weight", "t_resample", "t_impact", "h2d_s", "d2h_s",
        "deadline_frac", "cycle_p99_ms", "cycle_max_ms", "cycle_mean_ms", "rmse_pos_m",
        "impact_err_m", "impact_spread_m", "h2d_mb", "d2h_mb", "t_setup")}
    copies = [fnum(r, "h2d_s", 0) + fnum(r, "d2h_s", 0) for r in rows]
    kern = [sum(fnum(r, k, 0) for k in ("t_predict", "t_weight", "t_resample", "t_impact"))
            for r in rows]
    tot = [fnum(r, "t_total") for r in rows]
    out["copies"] = st.median(copies)
    out["kernels"] = st.median(kern)
    out["share_dev"] = st.median([c / (c + k) if c + k > 0 else 0 for c, k in zip(copies, kern)])
    out["share_wall"] = st.median([c / t if t > 0 else 0 for c, t in zip(copies, tot)])
    out["host"] = st.median([max(t - c - k, 0.0) for c, k, t in zip(copies, kern, tot)])
    out["n"] = len(rows)
    return out


def loglog_interp(xs, ys, x):
    """Interpolate y(x) on log-log axes inside [min xs, max xs]; else None."""
    pts = sorted((a, b) for a, b in zip(xs, ys) if a > 0 and b > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
    if pts and x == pts[-1][0]:
        return pts[-1][1]
    return None


def break_even(gx, gy, cx, cy):
    """Crossing of the GPU and CPU curves in log-log space, or a statement."""
    grid = sorted(set(gx) | set(cx))
    diffs = []
    for x in grid:
        g, c = loglog_interp(gx, gy, x), loglog_interp(cx, cy, x)
        if g is not None and c is not None:
            diffs.append((x, math.log(g) - math.log(c)))
    if not diffs:
        return None, "no overlapping N range with the CPU reference"
    for (x0, d0), (x1, d1) in zip(diffs, diffs[1:]):
        if d0 == 0:
            return x0, f"break-even at N = {x0:.3g}"
        if d0 * d1 < 0:
            f = d0 / (d0 - d1)
            xb = math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
            return xb, f"break-even at N ~ {xb:.3g} (log-log interpolation)"
    lo, hi = diffs[0][0], diffs[-1][0]
    if all(d < 0 for _, d in diffs):
        return None, f"GPU faster over the whole compared range N = {lo:.3g}..{hi:.3g} (break-even below)"
    return None, f"CPU faster over the whole compared range N = {lo:.3g}..{hi:.3g} (break-even above)"


def series_label(key):
    dev, prec, tr = key
    t = "resident" if tr == "resident" else "copy every update"
    return f"{short_device(dev)}, {prec.upper()}, {t}"


def main(argv):
    gpu_paths, cpu_paths, out = [], [], None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--cpu":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                cpu_paths.append(argv[i]); i += 1
            continue
        if a == "--out":
            out = argv[i + 1]; i += 2; continue
        gpu_paths.append(a); i += 1
    if not gpu_paths:
        print(__doc__); return 2
    if not cpu_paths:
        cpu_paths = ["results/opt_resample_37988.csv"]
    out = out or str(Path(gpu_paths[0]).with_suffix(""))

    gpu = load_gpu(gpu_paths)
    cpu = load_cpu(cpu_paths)
    if not gpu:
        print("no GPU rows found"); return 1
    devices = sorted({k[0] for k in gpu})
    dcol = {d: DEVICE_COLORS[i % len(DEVICE_COLORS)] for i, d in enumerate(devices)}
    keys = sorted(gpu, key=lambda k: (devices.index(k[0]), k[2] != "resident", k[1]))
    G = {k: {n: derived(rows) for n, rows in gpu[k].items()} for k in keys}
    C = {n: derived(rows) for n, rows in cpu.items()}
    cx = sorted(C)
    cy = [C[n]["t_total"] for n in cx]

    # ---------------- figure 1: time vs N + speedup ----------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    if cx:
        ax.plot(cx, cy, color=CPU_COLOR, marker="D", label="CPU, 32 cores (OpenMP)")
    notes = []
    for k in keys:
        ns = sorted(G[k]); ts = [G[k][n]["t_total"] for n in ns]
        ls, mk = STYLE.get((k[1], k[2]), ("-", "o"))
        ax.plot(ns, ts, color=dcol[k[0]], linestyle=ls, marker=mk, label=series_label(k))
        xb, msg = break_even(ns, ts, cx, cy)
        notes.append((k, msg))
        if xb:
            yb = loglog_interp(cx, cy, xb)
            ax.plot([xb], [yb], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=dcol[k[0]], markeredgewidth=2, linestyle="none")
            ax.annotate(f"{xb:.2g}", (xb, yb), textcoords="offset points", xytext=(8, -14),
                        color=INK2, fontsize=9)
        sp = [(n, loglog_interp(cx, cy, n) / G[k][n]["t_total"]) for n in ns
              if loglog_interp(cx, cy, n) is not None]
        if sp:
            ax2.plot([a for a, _ in sp], [b for _, b in sp], color=dcol[k[0]], linestyle=ls,
                     marker=mk, label=series_label(k))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("particles N"); ax.set_ylabel("time for 200 updates (s)")
    ax.set_title("Tracker run time vs particle count", loc="left")
    ax.legend(fontsize=8)
    ax2.axhline(1.0, color=INK2, linewidth=1)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("particles N"); ax2.set_ylabel("speedup vs CPU 32 cores (×)")
    ax2.set_title("GPU speedup (CPU interpolated at the GPU's N)", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}_time.png", dpi=150); plt.close(fig)

    # ---------------- figure 2: transfer share ----------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for k in keys:
        ns = sorted(G[k]); ls, mk = STYLE.get((k[1], k[2]), ("-", "o"))
        ax.plot(ns, [100 * G[k][n]["share_dev"] for n in ns], color=dcol[k[0]],
                linestyle=ls, marker=mk, label=series_label(k))
        ax2.plot(ns, [100 * G[k][n]["share_wall"] for n in ns], color=dcol[k[0]],
                 linestyle=ls, marker=mk, label=series_label(k))
    ax.set_title("Copies / (copies + kernels), device time", loc="left")
    ax2.set_title("Copies / total run time (wall clock)", loc="left")
    for a in (ax, ax2):
        a.set_xscale("log"); a.set_xlabel("particles N"); a.set_ylim(bottom=0)
    ax.set_ylabel("transfer share (%)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{out}_transfer.png", dpi=150); plt.close(fig)

    # ---------------- figure 3: per-stage split ----------------
    main_keys = [k for k in keys if k[1] == "fp64" and k[2] == "resident"] or keys[:1]
    groups = []   # (title, {n: derived})
    if C:
        groups.append(("CPU, 32 cores", C))
    for k in main_keys:
        groups.append((f"{short_device(k[0])}, FP64", G[k]))
    stages = [("predict", "t_predict"), ("weight", "t_weight"), ("resample", "t_resample"),
              ("impact", "t_impact"), ("copies", "copies"), ("host / launch", "host")]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.4), sharey=True,
                             squeeze=False)
    for ax, (title, D) in zip(axes[0], groups):
        ns = sorted(D)
        xs = list(range(len(ns)))
        bottom = [0.0] * len(ns)
        for name, col in stages:
            if title.startswith("CPU") and name in ("copies", "host / launch"):
                vals = [0.0] * len(ns)
                if name == "host / launch":   # CPU: total minus stages (control flow, timers)
                    vals = [max(D[n]["t_total"] - D[n]["kernels"], 0.0) for n in ns]
            else:
                vals = [D[n][col] if not math.isnan(D[n][col]) else 0.0 for n in ns]
            frac = [100 * v / D[n]["t_total"] if D[n]["t_total"] > 0 else 0 for v, n in zip(vals, ns)]
            ax.bar(xs, frac, bottom=bottom, color=STAGE_COLORS[name], width=0.7,
                   edgecolor=SURF, linewidth=1.5, label=name)
            bottom = [b + f for b, f in zip(bottom, frac)]
        for x, n in zip(xs, ns):
            ax.annotate(f"{D[n]['t_total']:.2g}s", (x, 101), ha="center", va="bottom",
                        fontsize=7, color=INK2)
        ax.set_xticks(xs); ax.set_xticklabels([f"{n:.0e}".replace("e+0", "e") for n in ns],
                                              fontsize=8)
        ax.set_title(title, loc="left", fontsize=10); ax.set_xlabel("particles N")
        ax.set_ylim(0, 110); ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("share of total run time (%)")
    axes[0][-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(); fig.savefig(f"{out}_stages.png", dpi=150); plt.close(fig)

    # ---------------- figure 4: deadline ----------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    if cx:
        ax.plot(cx, [100 * C[n]["deadline_frac"] for n in cx], color=CPU_COLOR, marker="D",
                label="CPU, 32 cores (OpenMP)")
        ax2.plot(cx, [C[n]["cycle_max_ms"] for n in cx], color=CPU_COLOR, marker="D",
                 linestyle="--", label="CPU, 32 cores: worst update")
    for k in keys:
        ns = sorted(G[k]); ls, mk = STYLE.get((k[1], k[2]), ("-", "o"))
        ax.plot(ns, [100 * G[k][n]["deadline_frac"] for n in ns], color=dcol[k[0]],
                linestyle=ls, marker=mk, label=series_label(k))
        if k[1] == "fp64":
            ax2.plot(ns, [G[k][n]["cycle_p99_ms"] for n in ns], color=dcol[k[0]], linestyle=ls,
                     marker=mk, label=f"{series_label(k)}: p99")
    ax2.axhline(DEADLINE_MS, color=INK2, linewidth=1)
    ax2.annotate("100 ms deadline", (ax2.get_xlim()[0], DEADLINE_MS), xytext=(4, 4),
                 textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_ylim(-3, 103)
    ax.set_xlabel("particles N"); ax.set_ylabel("updates within 100 ms (%)")
    ax.set_title("Deadline hit-rate", loc="left"); ax.legend(fontsize=8)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("particles N"); ax2.set_ylabel("update latency (ms)")
    ax2.set_title("Per-update latency (GPU p99; CPU worst case)", loc="left")
    ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}_deadline.png", dpi=150); plt.close(fig)

    # ---------------- table ----------------
    print(f"CPU reference: {', '.join(cpu_paths)} (32 threads, parallel resample), "
          f"N = {', '.join(f'{n:.0e}' for n in cx) or 'none'}\n")
    print("| series | N | runs | total (s) | CPU 32 (s) | speedup | predict / weight / resample / impact (s) "
          "| copies (s) | transfer share dev / wall | host (s) | in deadline | p99 / max (ms) | RMSE (m) | setup (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        for n in sorted(G[k]):
            d = G[k][n]
            c = loglog_interp(cx, cy, n)
            exact = n in C
            cs = f"{c:.3f}{'' if exact else '*'}" if c else "-"
            spd = f"{c / d['t_total']:.2f}x" if c else "-"
            print(f"| {series_label(k)} | {n:.0e} | {d['n']} | {d['t_total']:.3f} | {cs} | {spd} "
                  f"| {d['t_predict']:.3f} / {d['t_weight']:.3f} / {d['t_resample']:.3f} / {d['t_impact']:.3f} "
                  f"| {d['copies']:.4f} | {100 * d['share_dev']:.1f}% / {100 * d['share_wall']:.1f}% "
                  f"| {d['host']:.3f} | {100 * d['deadline_frac']:.0f}% "
                  f"| {d['cycle_p99_ms']:.1f} / {d['cycle_max_ms']:.1f} | {d['rmse_pos_m']:.2f} "
                  f"| {d['t_setup']:.2f} |")
    print("\n(* CPU time interpolated log-log between measured N; '-' = outside the CPU range)\n")
    print("Break-even vs CPU 32 cores:")
    for k, msg in notes:
        print(f"  {series_label(k)}: {msg}")

    # FP32 vs FP64 on the same device / transfer
    pairs = [(k, (k[0], "fp32", k[2])) for k in keys if k[1] == "fp64" and (k[0], "fp32", k[2]) in G]
    if pairs:
        print("\nFP32 vs FP64 (same device, resident):")
        print("| device | N | time FP64 / FP32 (s) | FP32 gain | RMSE FP64 / FP32 (m) "
              "| impact err FP64 / FP32 (m) | spread FP64 / FP32 (m) |")
        print("|---|---|---|---|---|---|---|")
        for k64, k32 in pairs:
            for n in sorted(set(G[k64]) & set(G[k32])):
                a, b = G[k64][n], G[k32][n]
                print(f"| {short_device(k64[0])} | {n:.0e} | {a['t_total']:.3f} / {b['t_total']:.3f} "
                      f"| {a['t_total'] / b['t_total']:.2f}x | {a['rmse_pos_m']:.2f} / {b['rmse_pos_m']:.2f} "
                      f"| {a['impact_err_m']:.1f} / {b['impact_err_m']:.1f} "
                      f"| {a['impact_spread_m']:.1f} / {b['impact_spread_m']:.1f} |")
    print(f"\nwrote {out}_time.png, {out}_transfer.png, {out}_stages.png, {out}_deadline.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
