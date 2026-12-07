#!/usr/bin/env python3
"""Plots + tables for the GPU experiment (slurm/gpu_cuda.sh, slurm/gpu_acc.sh).

usage: python3 scripts/plot_gpu.py GPU_CSV [GPU_CSV ...]
                                   [--cpu CPU_CSV ...] [--out PREFIX] [--src DIR]

  GPU_CSV   results/gpu_{cuda,acc}_<node>_<job>.csv; pass one per GPU node and
            programming model to put haskell / julia and CUDA / OpenACC on the
            same figures (series are told apart by the backend column).
  --cpu     CPU reference CSV(s); default results/opt_resample_37988.csv.
            Rows with threads == 32 and resample_mode == parallel are the
            "CPU, 32 cores" curve (median over repeats per N). Add a CSV with
            more particle counts (e.g. from slurm/cpu_breakeven.sh) to cover
            the small-N end of the break-even.
  --out     output prefix (default: the first GPU CSV without .csv)
  --src     source directory for the lines-of-code table (default: src)

Writes  <prefix>_time.png      time vs N, GPU series vs CPU 32 cores; speedup
        <prefix>_transfer.png  transfer share of device time / wall time
        <prefix>_stages.png    per-stage split of the update (100 % bars)
        <prefix>_deadline.png  deadline hit-rate and update latency vs N
        <prefix>_models.png    FP64 resident only: CPU 32 cores vs CUDA vs
                               OpenACC, time vs N and seconds per stage
and prints a markdown table, the break-even estimate, the FP32 vs FP64
accuracy comparison and the programming-model table (code size, time at
1e6 / 1e7, transfer share).

Series = (backend, device, precision, transfer) from the CSV columns; medians
over repeats. Colour: hue = programming model (CUDA blue, OpenACC orange),
darker shade = second GPU. Line style = precision / transfer.

Stage times are not measured the same way by every back end: CUDA = device
time between cudaEvents; OpenACC = host wall time around the constructs
(includes launch, implicit waits and the small reduction copies, so its
"host / launch" share is ~0 and its resident transfer share only counts
explicit copies, i.e. 0). Compare t_total first. Break-even = where the GPU and CPU time curves cross, by linear
interpolation in log N / log t between measured points (never extrapolated).

matplotlib 3.7 + standard library only.
"""
import csv
import difflib
import math
import re
import statistics as st
import sys
from collections import defaultdict, namedtuple
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Palette (same surfaces / inks as scripts/compare_resample.py). Categorical
# hues in fixed order, one per GPU device; CPU is the neutral ink.
BACKEND_SHADES = {  # programming model -> shades, one per GPU device
    "cuda": ["#257de0", "#0d4f99", "#7fb3ee"],
    "openacc": ["#f47230", "#a8430f", "#f8a77c"]}
OTHER_SHADES = ["#00b894", "#007a62", "#7fdcc8"]
BACKEND_NAME = {"cuda": "CUDA", "openacc": "OpenACC"}
# back end -> its source files (lines-of-code table)
BACKEND_SRC = {"cpu-omp": ["pf_backend_cpu.h"], "cuda": ["pf_track_cuda.cu"],
               "openacc": ["pf_backend_acc.h", "pf_track_acc.c"]}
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
STAGES = [("predict", "t_predict"), ("weight", "t_weight"), ("resample", "t_resample"),
          ("impact", "t_impact"), ("copies", "copies"), ("host / launch", "host")]
DEADLINE_MS = 100.0


def fnum(r, k, default=float("nan")):
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None) else default
    except ValueError:
        return default


Series = namedtuple("Series", "backend device prec transfer")


def norm_device(dev):
    """CUDA reports '<name> sm_89', OpenACC only '<name>': same GPU, same key."""
    return re.sub(r"\s+sm_\d+$", "", dev.strip())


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
                key = Series(r.get("backend") or "?", norm_device(r["device"]),
                             r["precision"], r["transfer"])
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
        "impact_err_m", "impact_spread_m", "h2d_mb", "d2h_mb", "t_setup", "steps")}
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


def stage_seconds(d, cpu):
    """Seconds per stage for one (series, N). CPU rows have no copies; their
    'host' is total minus stages (control flow, timers)."""
    out = {}
    for name, col in STAGES:
        if cpu and name == "copies":
            v = 0.0
        elif cpu and name == "host / launch":
            v = max(d["t_total"] - d["kernels"], 0.0)
        else:
            v = d[col]
        out[name] = 0.0 if math.isnan(v) else v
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


def backend_name(b):
    return BACKEND_NAME.get(b, b)


def series_label(k):
    t = "resident" if k.transfer == "resident" else "copy every update"
    return f"{backend_name(k.backend)} · {short_device(k.device)}, {k.prec.upper()}, {t}"


def code_lines(path):
    """Non-blank, non-comment lines of a C / CUDA file (block and // comments)."""
    out, in_block = [], False
    for line in Path(path).read_text().splitlines():
        t = line.strip()
        if in_block:
            if "*/" in t:
                in_block, t = False, t.split("*/", 1)[1].strip()
            else:
                continue
        if t.startswith("/*"):
            if "*/" not in t:
                in_block = True
                continue
            t = t.split("*/", 1)[1].strip()
        if not t or t.startswith("//"):
            continue
        out.append(t)
    return out


def loc_table(src, backends):
    """{backend: (code lines, +lines vs CPU back end, -lines, model-specific lines)}"""
    res = {}
    cpu_files = [Path(src) / f for f in BACKEND_SRC["cpu-omp"]]
    if not all(f.exists() for f in cpu_files):
        return res
    cpu = [l for f in cpu_files for l in code_lines(f)]
    for b in backends:
        files = [Path(src) / f for f in BACKEND_SRC.get(b, [])]
        if not files or not all(f.exists() for f in files):
            continue
        lines = [l for f in files for l in code_lines(f)]
        add = rem = 0
        for d in difflib.ndiff(cpu, lines):
            add += d.startswith("+ ")
            rem += d.startswith("- ")
        if b == "openacc":
            spec = sum(l.startswith("#pragma acc") for l in lines)
            what = "#pragma acc lines"
        elif b == "cuda":
            spec = sum(("__global__" in l) or ("<<<" in l) or bool(re.search(r"\b(cuda|cub)\w*\(|cub::", l))
                       for l in lines)
            what = "kernel / launch / CUDA API lines"
        else:
            spec = sum(l.startswith("#pragma omp") for l in lines)
            what = "#pragma omp lines"
        res[b] = (len(lines), add, rem, spec, what)
    return res


def main(argv):
    gpu_paths, cpu_paths, out, src = [], [], None, "src"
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
        if a == "--src":
            src = argv[i + 1]; i += 2; continue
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
    devices = sorted({k.device for k in gpu})
    backends = sorted({k.backend for k in gpu}, key=lambda b: (b != "cuda", b))

    def color(k):
        shades = BACKEND_SHADES.get(k.backend, OTHER_SHADES)
        return shades[devices.index(k.device) % len(shades)]

    keys = sorted(gpu, key=lambda k: (devices.index(k.device), backends.index(k.backend),
                                      k.transfer != "resident", k.prec))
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
        ls, mk = STYLE.get((k.prec, k.transfer), ("-", "o"))
        ax.plot(ns, ts, color=color(k), linestyle=ls, marker=mk, label=series_label(k))
        xb, msg = break_even(ns, ts, cx, cy)
        notes.append((k, msg))
        if xb:
            yb = loglog_interp(cx, cy, xb)
            ax.plot([xb], [yb], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=color(k), markeredgewidth=2, linestyle="none")
            ax.annotate(f"{xb:.2g}", (xb, yb), textcoords="offset points", xytext=(8, -14),
                        color=INK2, fontsize=9)
        sp = [(n, loglog_interp(cx, cy, n) / G[k][n]["t_total"]) for n in ns
              if loglog_interp(cx, cy, n) is not None]
        if sp:
            ax2.plot([a for a, _ in sp], [b for _, b in sp], color=color(k), linestyle=ls,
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
        ns = sorted(G[k]); ls, mk = STYLE.get((k.prec, k.transfer), ("-", "o"))
        ax.plot(ns, [100 * G[k][n]["share_dev"] for n in ns], color=color(k),
                linestyle=ls, marker=mk, label=series_label(k))
        ax2.plot(ns, [100 * G[k][n]["share_wall"] for n in ns], color=color(k),
                 linestyle=ls, marker=mk, label=series_label(k))
    ax.set_title("Copies / (copies + kernels), device time", loc="left")
    ax2.set_title("Copies / total run time (wall clock)", loc="left")
    for a in (ax, ax2):
        a.set_xscale("log"); a.set_xlabel("particles N"); a.set_ylim(bottom=0)
    ax.set_ylabel("transfer share (%)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{out}_transfer.png", dpi=150); plt.close(fig)

    # ---------------- figure 3: per-stage split ----------------
    main_keys = [k for k in keys if k.prec == "fp64" and k.transfer == "resident"] or keys[:1]
    groups = []   # (title, {n: derived})
    if C:
        groups.append(("CPU, 32 cores", C))
    for k in main_keys:
        groups.append((f"{backend_name(k.backend)} · {short_device(k.device)}, FP64", G[k]))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.4), sharey=True,
                             squeeze=False)
    for ax, (title, D) in zip(axes[0], groups):
        ns = sorted(D)
        xs = list(range(len(ns)))
        bottom = [0.0] * len(ns)
        secs = [stage_seconds(D[n], title.startswith("CPU")) for n in ns]
        for name, _ in STAGES:
            vals = [sd[name] for sd in secs]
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
        ns = sorted(G[k]); ls, mk = STYLE.get((k.prec, k.transfer), ("-", "o"))
        ax.plot(ns, [100 * G[k][n]["deadline_frac"] for n in ns], color=color(k),
                linestyle=ls, marker=mk, label=series_label(k))
        if k.prec == "fp64":
            ax2.plot(ns, [G[k][n]["cycle_p99_ms"] for n in ns], color=color(k), linestyle=ls,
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

    # ---------------- figure 5: programming models (FP64, resident) ----------------
    mkeys = [k for k in keys if k.prec == "fp64" and k.transfer == "resident"]
    common = sorted(set.intersection(*[set(G[k]) for k in mkeys])) if mkeys else []
    bar_ns = [n for n in (1_000_000, 10_000_000) if n in common] or common[-2:]
    fig = plt.figure(figsize=(5.4 + 3.4 * len(bar_ns), 4.8))
    gs = fig.add_gridspec(1, 1 + len(bar_ns), width_ratios=[1.5] + [1] * len(bar_ns))
    ax = fig.add_subplot(gs[0])
    if cx:
        ax.plot(cx, cy, color=CPU_COLOR, marker="D", label="CPU, 32 cores (OpenMP)")
    for k in mkeys:
        ns = sorted(G[k])
        ls = ["-", "--", ":"][devices.index(k.device) % 3]
        ax.plot(ns, [G[k][n]["t_total"] for n in ns], color=color(k), linestyle=ls, marker="o",
                label=f"{backend_name(k.backend)} · {short_device(k.device)}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("particles N"); ax.set_ylabel("time for 200 updates (s)")
    ax.set_title("CPU vs CUDA vs OpenACC (FP64, resident)", loc="left")
    ax.legend(fontsize=8)
    for j, n in enumerate(bar_ns):
        axb = fig.add_subplot(gs[1 + j])
        bars = []
        if n in C:
            bars.append(("CPU\n32 cores", stage_seconds(C[n], True), C[n]["t_total"]))
        for k in mkeys:
            dev = " ".join(short_device(k.device).split()[:3]) if len(devices) > 1 else ""
            bars.append((f"{backend_name(k.backend)}\n{dev}".strip(), stage_seconds(G[k][n], False),
                         G[k][n]["t_total"]))
        xs = list(range(len(bars)))
        bottom = [0.0] * len(bars)
        for name, _ in STAGES:
            vals = [b[1][name] for b in bars]
            axb.bar(xs, vals, bottom=bottom, color=STAGE_COLORS[name], width=0.7,
                    edgecolor=SURF, linewidth=1.5, label=name)
            bottom = [a + v for a, v in zip(bottom, vals)]
        top = max(b[2] for b in bars) if bars else 1
        for x, b in zip(xs, bars):
            axb.annotate(f"{b[2]:.3g} s", (x, b[2]), xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8, color=INK2)
        axb.set_ylim(0, top * 1.12)
        axb.set_xticks(xs)
        axb.set_xticklabels([b[0] for b in bars], fontsize=7,
                            rotation=30 if len(devices) > 1 else 0, ha="right" if len(devices) > 1 else "center")
        axb.set_title(f"N = {n:.0e}".replace("e+0", "e"), loc="left")
        axb.set_ylabel("seconds (200 updates)"); axb.grid(axis="x", visible=False)
        if j == len(bar_ns) - 1:
            axb.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(); fig.savefig(f"{out}_models.png", dpi=150); plt.close(fig)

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
    pairs = [(k, k._replace(prec="fp32")) for k in keys
             if k.prec == "fp64" and k._replace(prec="fp32") in G]
    if pairs:
        print("\nFP32 vs FP64 (same device, resident):")
        print("| model · device | N | time FP64 / FP32 (s) | FP32 gain | RMSE FP64 / FP32 (m) "
              "| impact err FP64 / FP32 (m) | spread FP64 / FP32 (m) |")
        print("|---|---|---|---|---|---|---|")
        for k64, k32 in pairs:
            for n in sorted(set(G[k64]) & set(G[k32])):
                a, b = G[k64][n], G[k32][n]
                print(f"| {backend_name(k64.backend)} · {short_device(k64.device)} | {n:.0e} | {a['t_total']:.3f} / {b['t_total']:.3f} "
                      f"| {a['t_total'] / b['t_total']:.2f}x | {a['rmse_pos_m']:.2f} / {b['rmse_pos_m']:.2f} "
                      f"| {a['impact_err_m']:.1f} / {b['impact_err_m']:.1f} "
                      f"| {a['impact_spread_m']:.1f} / {b['impact_spread_m']:.1f} |")
    # programming-model comparison
    loc = loc_table(src, ["cpu-omp"] + backends)

    def at(D, n, f):
        return f(D[n]) if n in D else "-"

    print("\nProgramming models (FP64; time = median t_total for 200 updates; "
          "transfer share = explicit copies / t_total):")
    print("| model | device | code lines | diff vs CPU back end | model-specific lines "
          "| time 1e6 / 1e7 (s) | speedup vs CPU 32, 1e6 / 1e7 | transfer share resident / step "
          "| D2H per update, resident |")
    print("|---|---|---|---|---|---|---|---|---|")

    def loc_cells(b):
        if b not in loc:
            return "- | - | -"
        n, a, r, spec, what = loc[b]
        diff = "(reference)" if b == "cpu-omp" else f"+{a} / -{r}"
        return f"{n} | {diff} | {spec} {what}"

    if C:
        t6 = at(C, 1_000_000, lambda d: f"{d['t_total']:.3f}")
        t7 = at(C, 10_000_000, lambda d: f"{d['t_total']:.3f}")
        print(f"| CPU OpenMP | 32 cores | {loc_cells('cpu-omp')} | {t6} / {t7} | 1 / 1 | - | - |")
    for k in mkeys:
        D = G[k]
        t6 = at(D, 1_000_000, lambda d: f"{d['t_total']:.3f}")
        t7 = at(D, 10_000_000, lambda d: f"{d['t_total']:.3f}")
        sp = []
        for n in (1_000_000, 10_000_000):
            c = loglog_interp(cx, cy, n)
            sp.append(f"{c / D[n]['t_total']:.1f}x" if (c and n in D) else "-")
        ks = k._replace(transfer="step")
        sr = f"{100 * D[max(D)]['share_wall']:.2f}%" if D else "-"
        if ks in G and G[ks]:
            nstep = 1_000_000 if 1_000_000 in G[ks] else max(G[ks])
            ss = f"{100 * G[ks][nstep]['share_wall']:.0f}% (N={nstep:.0e})".replace("e+0", "e")
        else:
            ss = "not run"
        d2h = "-"
        nb = max(D) if D else None
        if nb and D[nb]["steps"] > 0 and not math.isnan(D[nb]["d2h_mb"]):
            d2h = f"{D[nb]['d2h_mb'] * 1e6 / D[nb]['steps']:.0f} B"
        print(f"| {backend_name(k.backend)} | {short_device(k.device)} | {loc_cells(k.backend)} "
              f"| {t6} / {t7} | {sp[0]} / {sp[1]} | {sr} / {ss} | {d2h} |")
    print("\n(code lines: non-blank, non-comment lines of the back-end file(s) in "
          f"{src}/; diff = lines added / removed vs pf_backend_cpu.h (difflib). "
          "Resident transfer share at the largest N. OpenACC: the reduction results "
          "(the D2H column) are inside its stage times, so its resident share is 0 by "
          "construction; CUDA times those copies separately.)")
    print(f"\nwrote {out}_time.png, {out}_transfer.png, {out}_stages.png, {out}_deadline.png, "
          f"{out}_models.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
