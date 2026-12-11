#!/usr/bin/env python3
"""Plots + tables for the debris footprint stage (slurm/debris_cpu.sh,
slurm/debris_gpu.sh).

usage: python3 scripts/plot_debris.py --cpu CPU_CSV [--off OFF_CSV]
                                      [--gpu GPU_CSV ...] [--map MAP_CSV]
                                      [--out PREFIX]

  --cpu   results/debris_cpu_<job>.csv (labels thr_T, k_K, m_M, alt_H, q_Q,
          conv_K_M, map)
  --off   results/debris_cpu_off_<job>.csv: the same runs without the stage
          (worst update without debris, for the deadline figure)
  --gpu   results/debris_gpu_<node>_<job>.csv, one per GPU node (labels k_K,
          m_M, big_K_M, with a _fp32 suffix for the FP32 build)
  --map   results/debris_map_<job>.csv: fragment impacts of the map run
  --out   output prefix (default results/debris)

Writes  <prefix>_threads.png      CPU: time per evaluation vs threads, speedup
        <prefix>_cost.png         time per evaluation and worst update vs
                                  fragments per evaluation (M_d x K), CPU 32
                                  cores vs each GPU, against 100 ms
        <prefix>_convergence.png  footprint statistics vs fragments (|stat -
                                  reference|, reference = most fragments)
        <prefix>_map.png          footprint: density grid, 95 % ellipse,
                                  convex hull, zones, arrival-time histogram
and prints markdown tables (threads, cost and deadline, triggers,
convergence) to stdout.

"time per evaluation" = t_debris / n_debris (host wall time of the stage,
which blocks until its results are on the host); "worst update" =
cycle_max_ms, the whole update (tracker + impact + debris). Medians over
repeats. matplotlib 3.7 + numpy.
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np

# Palette and style of scripts/plot_gpu.py (same surfaces / inks).
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#fcfcfb"
CPU_COLOR = "#1f1f1e"
GPU_SHADES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
DEADLINE_COLOR = "#d63b3b"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})
DEADLINE_MS = 100.0


def fnum(r, k, default=float("nan")):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return default


def load(paths):
    rows = []
    for p in paths or []:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("label"):
                    r["_src"] = p
                    rows.append(r)
    return rows


def short_device(dev):
    d = dev.replace("NVIDIA ", "").replace("Generation", "").strip()
    return " ".join(d.split())


def group(rows, keyf):
    g = defaultdict(list)
    for r in rows:
        k = keyf(r)
        if k is not None:
            g[k].append(r)
    return g


def med(rows, f):
    v = [f(r) for r in rows]
    v = [x for x in v if not math.isnan(x)]
    return st.median(v) if v else float("nan")


def eval_ms(r):
    n = fnum(r, "n_debris", 0)
    return 1e3 * fnum(r, "t_debris") / n if n > 0 else float("nan")


def frags(r):
    return fnum(r, "fragments") * fnum(r, "debris_members")


def summary(rows):
    """label -> dict of medians over repeats"""
    out = {}
    for lab, rs in group(rows, lambda r: r["label"]).items():
        out[lab] = {
            "n": len(rs), "K": fnum(rs[0], "fragments"), "M": fnum(rs[0], "debris_members"),
            "frags": frags(rs[0]), "threads": fnum(rs[0], "threads"),
            "eval_ms": med(rs, eval_ms), "eval_dev_ms": med(rs, lambda r: 1e3 * fnum(r, "t_debris_dev") / max(fnum(r, "n_debris", 1), 1)),
            "debris_ms_max": med(rs, lambda r: fnum(r, "debris_ms_max")),
            "cycle_max": med(rs, lambda r: fnum(r, "cycle_max_ms")),
            "cycle_p99": med(rs, lambda r: fnum(r, "cycle_p99_ms")),
            "deadline": med(rs, lambda r: fnum(r, "deadline_frac")),
            "device": short_device(rs[0].get("device", "")), "backend": rs[0].get("backend", ""),
            "precision": rs[0].get("precision", ""), "row": rs[0], "rows": rs,
        }
    return out


def gpu_series(paths):
    """[(name, summary)] one per GPU CSV (device from the rows)."""
    out = []
    for p in paths or []:
        rows = load([p])
        if not rows:
            continue
        s = summary(rows)
        dev = next(iter(s.values()))["device"]
        be = next(iter(s.values()))["backend"]
        name = f"{'CUDA' if be == 'cuda' else be} {dev}"
        out.append((name, s))
    return out


def sweep(s, prefixes, fp32=False):
    """points (frags, entry) of the labels with one of the prefixes."""
    pts = []
    for lab, e in s.items():
        is32 = lab.endswith("_fp32")
        if is32 != fp32:
            continue
        base = lab[:-5] if is32 else lab
        if any(base.startswith(p) for p in prefixes) and not math.isnan(e["frags"]):
            pts.append((e["frags"], e, base))
    return sorted(pts, key=lambda x: x[0])


def cpu_threads(C):
    """thread count of the K / M_d sweeps (the max of the job)"""
    t = [e["threads"] for l, e in C.items() if l.startswith(("k_", "m_"))]
    return int(max(t)) if t else 32


def fmt(x, d=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


# ---------------------------------------------------------------------- #
def plot_threads(C, out):
    pts = sorted(((e["threads"], e) for lab, e in C.items() if lab.startswith("thr_")),
                 key=lambda x: x[0])
    if not pts:
        return []
    T = [t for t, _ in pts]
    ms = [e["eval_ms"] for _, e in pts]
    t1 = ms[0] * T[0]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax.plot(T, ms, color=CPU_COLOR, marker="D", label="debris stage (K=32, M_d=2000)")
    ax.plot(T, [t1 / t for t in T], color=INK2, linestyle=":", linewidth=1, label="ideal")
    ax.axhline(DEADLINE_MS, color=DEADLINE_COLOR, linewidth=1, linestyle="--", label="100 ms")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(T); ax.set_xticklabels([str(int(t)) for t in T])
    ax.set_xlabel("OpenMP threads"); ax.set_ylabel("ms per debris evaluation")
    ax.set_title("CPU: time per evaluation", loc="left"); ax.legend()
    sp = [t1 / m for m in ms]
    ax2.plot(T, sp, color=CPU_COLOR, marker="D", label="speedup")
    ax2.plot(T, T, color=INK2, linestyle=":", linewidth=1, label="ideal")
    ax2.set_xscale("log", base=2); ax2.set_yscale("log", base=2)
    ax2.set_xticks(T); ax2.set_xticklabels([str(int(t)) for t in T])
    ax2.set_yticks(T); ax2.set_yticklabels([str(int(t)) for t in T])
    for t, s in zip(T, sp):
        ax2.annotate(f"{100 * s / t:.0f}%", (t, s), textcoords="offset points", xytext=(4, -12),
                     fontsize=8, color=INK2)
    ax2.set_xlabel("OpenMP threads"); ax2.set_ylabel(f"speedup vs {int(T[0])} thread(s)")
    ax2.set_title("speedup (labels: parallel efficiency)", loc="left"); ax2.legend()
    fig.tight_layout(); fig.savefig(f"{out}_threads.png", dpi=150); plt.close(fig)
    return [(int(t), e["eval_ms"], t1 / e["eval_ms"], t1 / e["eval_ms"] / t, e["cycle_max"]) for t, e in pts]


def plot_cost(C, G, off, out):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    series = [(f"CPU {cpu_threads(C)} cores (OpenMP)", C, CPU_COLOR, "D", False)]
    for i, (name, s) in enumerate(G):
        col = GPU_SHADES[i % len(GPU_SHADES)]
        series.append((f"{name} FP64", s, col, "o", False))
        if any(l.endswith("_fp32") for l in s):
            series.append((f"{name} FP32", s, col, "s", True))
    for name, s, col, mk, fp32 in series:
        for prefixes, ls, tag in ((("k_",), "-", "K sweep"), (("m_", "big_"), "--", "M_d sweep")):
            pts = sweep(s, prefixes, fp32)
            if not pts:
                continue
            x = [p[0] for p in pts]
            alpha = 0.55 if fp32 else 1.0
            ax.plot(x, [p[1]["eval_ms"] for p in pts], color=col, linestyle=ls, marker=mk,
                    alpha=alpha, label=f"{name}, {tag}")
            ax2.plot(x, [p[1]["cycle_max"] for p in pts], color=col, linestyle=ls, marker=mk,
                     alpha=alpha, label=f"{name}, {tag}")
    for a in (ax, ax2):
        a.axhline(DEADLINE_MS, color=DEADLINE_COLOR, linewidth=1, linestyle="--")
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("fragments per evaluation (M_d x K)")
    if off:
        cm = med(off, lambda r: fnum(r, "cycle_max_ms"))
        ax2.axhline(cm, color=INK2, linewidth=1, linestyle=":")
        ax2.annotate(f"stage off, CPU: {cm:.1f} ms", (ax2.get_xlim()[0], cm), xytext=(4, 4),
                     textcoords="offset points", fontsize=8, color=INK2)
    ax.set_ylabel("ms per debris evaluation"); ax.set_title("debris stage: time per evaluation", loc="left")
    ax2.set_ylabel("worst update, ms (cycle_max)"); ax2.set_title("whole update vs the 100 ms deadline", loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}_cost.png", dpi=150); plt.close(fig)


def plot_convergence(C, out):
    conv = {lab: e for lab, e in C.items() if lab.startswith("conv_")}
    if len(conv) < 2:
        return None
    ref_lab = max(conv, key=lambda l: conv[l]["frags"])
    ref = conv[ref_lab]["row"]

    def zone0(r, col):
        v = r.get(col, "")
        return float(v.split(";")[0]) if v else float("nan")
    # (title, value, per_k): per_k = the statistic depends on K itself (P(any
    # debris) grows with the number of pieces), so its reference is the run
    # with the most members at the same K; the others describe ONE fragment's
    # landing distribution and share the overall reference.
    stats = [("95% ellipse major axis (m)", lambda r: fnum(r, "deb_ell_a95_m"), False),
             ("95% ellipse minor axis (m)", lambda r: fnum(r, "deb_ell_b95_m"), False),
             ("mean landing x (m)", lambda r: fnum(r, "deb_mean_x"), False),
             ("arrival-time sd (s)", lambda r: fnum(r, "toa_sd_s"), False),
             ("zone 0: fraction of fragments", lambda r: zone0(r, "p_zone_frag"), False),
             ("zone 0: P(any debris), vs same-K reference", lambda r: zone0(r, "p_zone_any"), True)]
    Ks = sorted({e["K"] for e in conv.values()})
    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    table = []
    for (title, f, per_k), ax in zip(stats, axs.flat):
        rv = f(ref)
        for i, K in enumerate(Ks):
            same = {l: e for l, e in conv.items() if e["K"] == K}
            rl = max(same, key=lambda l: same[l]["frags"]) if per_k else ref_lab
            rk = f(conv[rl]["row"])
            pts = sorted((e["frags"], abs(f(e["row"]) - rk)) for l, e in same.items() if l != rl)
            if pts:
                ax.plot([p[0] for p in pts], [max(p[1], 1e-12) for p in pts], marker="o",
                        color=cmap(i / max(len(Ks) - 1, 1)), label=f"K={int(K)}")
        xs = sorted({e["frags"] for e in conv.values()})
        if xs and rv == rv and not per_k:
            # 1/sqrt guide anchored at the smallest run's error
            first = [abs(f(e["row"]) - rv) for e in conv.values() if e["frags"] == xs[0]]
            if first and first[0] > 0:
                ax.plot(xs, [first[0] * math.sqrt(xs[0] / x) for x in xs], color=INK2,
                        linestyle=":", linewidth=1, label="∝ 1/√(M_d K)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("fragments (M_d x K)", fontsize=8)
    axs.flat[0].set_ylabel(f"|value - reference ({ref_lab})|", fontsize=8)
    axs.flat[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}_convergence.png", dpi=150); plt.close(fig)
    for lab, e in sorted(conv.items(), key=lambda x: (x[1]["K"], x[1]["M"])):
        table.append((lab, int(e["K"]), int(e["M"]), int(e["frags"]),
                      [f(e["row"]) for _, f, _ in stats], e["eval_ms"]))
    return ref_lab, [t for t, _, _ in stats], table


def convex_hull(pts):
    """Andrew's monotone chain; pts (n, 2) -> hull vertices, counter-clockwise."""
    p = sorted(set(map(tuple, pts)))
    if len(p) < 3:
        return np.array(p)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return np.array(lo[:-1] + hi[:-1])


def hull_95(xy):
    """convex hull of the 95 % of points closest to the median (Mahalanobis)."""
    c = np.median(xy, axis=0)
    cov = np.cov(xy.T) + 1e-9 * np.eye(2)
    d = np.einsum("ij,jk,ik->i", xy - c, np.linalg.inv(cov), xy - c)
    keep = xy[d <= np.quantile(d, 0.95)]
    return convex_hull(keep)


def plot_map(path, cpu_rows, out):
    head = open(path).readline()
    tix = tiy = None
    if "true impact" in head:
        try:
            tix, tiy = map(float, head.split("true impact")[1].split()[:2])
        except ValueError:
            pass
    data = np.genfromtxt(path, delimiter=",", skip_header=1, names=True)
    if data.size == 0:
        return None
    xy = np.column_stack([data["x"], data["y"]]) / 1e3      # km
    toa = data["toa_s"]
    mrow = next((r for r in cpu_rows if r["label"] == "map"), None)
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1)
    span = np.ptp(xy, axis=0)
    cell = max(span.max() / 120, 0.05)                         # km
    bx = np.arange(xy[:, 0].min(), xy[:, 0].max() + cell, cell)
    by = np.arange(xy[:, 1].min(), xy[:, 1].max() + cell, cell)
    H, ex, ey = np.histogram2d(xy[:, 0], xy[:, 1], bins=[bx, by])
    dens = H.T / (len(xy) * cell * cell)                        # fraction per km^2
    dm = np.ma.masked_where(dens <= 0, dens)
    im = ax.pcolormesh(ex, ey, dm, cmap="magma_r", norm=matplotlib.colors.LogNorm(), shading="flat")
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label(f"fraction of fragments per km² ({cell * 1e3:.0f} m cells)", fontsize=8)
    hull = convex_hull(xy)
    h95 = hull_95(xy)
    ax.fill(hull[:, 0], hull[:, 1], fill=False, edgecolor=INK2, linewidth=1, linestyle=":",
            label="convex hull (all)")
    ax.fill(h95[:, 0], h95[:, 1], fill=False, edgecolor=INK, linewidth=1.5,
            label="convex hull (95% closest)")
    m = xy.mean(axis=0)
    cov = np.cov(xy.T)
    w, v = np.linalg.eigh(cov)
    ang = math.degrees(math.atan2(v[1, 1], v[0, 1]))
    k95 = math.sqrt(5.991464547107979)
    ax.add_patch(Ellipse(m, 2 * k95 * math.sqrt(w[1]), 2 * k95 * math.sqrt(w[0]), angle=ang,
                         fill=False, edgecolor="#257de0", linewidth=1.8, label="95% ellipse"))
    if mrow is not None:
        zs = mrow.get("zones", "")
        pa = mrow.get("p_zone_any", "").split(";")
        pf = mrow.get("p_zone_frag", "").split(";")
        for i, z in enumerate([z for z in zs.split(";") if z]):
            cx, cy, r = (float(t) / 1e3 for t in z.split(":"))
            lab = f"z{i}: P(any debris) {float(pa[i]):.2f}, fragments {100 * float(pf[i]):.1f}%" \
                if i < len(pa) and pa[i] else f"z{i}"
            ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor="#00b894", linewidth=1.5,
                                label=lab if i == 0 else None))
            ax.annotate(f"z{i}", (cx, cy), ha="center", va="center", fontsize=8,
                        fontweight="bold", color="#007a62")
            if i:      # one legend line per zone, the circle drawn once
                ax.plot([], [], linestyle="none", label=lab)
    if tix is not None:
        ax.plot([tix / 1e3], [tiy / 1e3], marker="x", color=DEADLINE_COLOR, markersize=9,
                linestyle="none", label="true impact (intact object)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x east (km)"); ax.set_ylabel("y north (km)")
    title = "debris footprint"
    if mrow is not None:
        title += (f": K={mrow['fragments']} x M_d={mrow['debris_members']}, break-up at "
                  f"{mrow['breakup_mode']} {float(mrow['breakup_value']):g}")
    ax.set_title(title, loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.hist(toa, bins=80, color="#257de0", edgecolor=SURF, linewidth=0.3)
    ax2.set_xlabel("time of arrival after the last update (s)")
    ax2.set_ylabel("fragments")
    ax2.set_title(f"arrival times: mean {toa.mean():.1f} s, sd {toa.std():.1f} s, "
                  f"{toa.min():.1f}..{toa.max():.1f} s", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}_map.png", dpi=150); plt.close(fig)
    area_h95 = 0.5 * abs(np.dot(h95[:, 0], np.roll(h95[:, 1], 1)) - np.dot(h95[:, 1], np.roll(h95[:, 0], 1)))
    return len(xy), area_h95, math.pi * k95 * k95 * math.sqrt(w[0] * w[1])


# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu", nargs="+", required=True)
    ap.add_argument("--off", nargs="*", default=[])
    ap.add_argument("--gpu", nargs="*", default=[])
    ap.add_argument("--map")
    ap.add_argument("--out", default="results/debris")
    a = ap.parse_args()
    cpu_rows = load(a.cpu)
    C = summary(cpu_rows)
    off = load(a.off)
    G = gpu_series(a.gpu)
    out = a.out

    print("# Debris footprint stage\n")
    print(f"CPU: {', '.join(a.cpu)}" + (f"; GPU: {', '.join(a.gpu)}" if a.gpu else ""))
    any_row = cpu_rows[0]
    print(f"\nFixed: N = {any_row['particles']} particles, {any_row['steps']} updates, "
          f"seed {any_row['seed']}, zones {any_row.get('zones', '')}; time per evaluation = "
          f"t_debris / n_debris (median of repeats); worst update = cycle_max_ms.\n")
    if off:
        print(f"Stage off (CPU, {off[0].get('threads', '')} threads): worst update "
              f"{med(off, lambda r: fnum(r, 'cycle_max_ms')):.1f} ms, mean "
              f"{med(off, lambda r: fnum(r, 'cycle_mean_ms')):.2f} ms, deadline hit rate "
              f"{100 * med(off, lambda r: fnum(r, 'deadline_frac')):.1f} %.\n")

    th = plot_threads(C, out)
    if th:
        print("## CPU thread scaling (K = 32, M_d = 2000)\n")
        print("| threads | ms / evaluation | speedup | efficiency | worst update (ms) |")
        print("|---:|---:|---:|---:|---:|")
        for t, ms, sp, eff, cm in th:
            print(f"| {t} | {ms:.1f} | {sp:.2f} | {100 * eff:.0f} % | {cm:.1f} |")
        print()

    plot_cost(C, G, off, out)
    print("## Cost and deadline vs fragments per evaluation\n")
    cols = [f"CPU {cpu_threads(C)} cores"] + [n for n, _ in G]
    hdr = "| sweep | K | M_d | fragments | " + " | ".join(
        f"{c}: ms/eval | {c}: worst update | {c}: ≤100 ms" for c in cols) + " | GPU speedup |"
    print(hdr)
    print("|" + "---|" * (4 + 3 * len(cols) + 1))
    labels = sorted({l for l in C if l.startswith(("k_", "m_"))} |
                    {l for _, s in G for l in s if l.startswith(("k_", "m_", "big_")) and not l.endswith("_fp32")},
                    key=lambda l: (l.split("_")[0], float(l.split("_")[1])))
    for lab in labels:
        src = C.get(lab) or next(s[lab] for _, s in G if lab in s)
        cells = []
        for s in [C] + [s for _, s in G]:
            e = s.get(lab)
            if e is None:
                cells += ["–", "–", "–"]
            else:
                ok = "yes" if e["cycle_max"] <= DEADLINE_MS else f"no ({100 * e['deadline']:.0f} %)"
                cells += [fmt(e["eval_ms"]), fmt(e["cycle_max"]), ok]
        sp = []
        for name, s in G:
            if lab in s and lab in C and s[lab]["eval_ms"] > 0:
                sp.append(f"{C[lab]['eval_ms'] / s[lab]['eval_ms']:.1f}x")
        print(f"| {lab} | {int(src['K'])} | {int(src['M'])} | {int(src['frags'])} | "
              + " | ".join(cells) + f" | {' / '.join(sp) or '–'} |")
    print("\n(≤100 ms: worst update of the run, tracker + impact + debris; in brackets the "
          "fraction of updates within 100 ms.)\n")
    for name, s in G:
        f32 = sweep(s, ("k_", "m_", "big_"), True)
        if f32:
            print(f"FP32 speedup over FP64 (time per evaluation) on {name}: " + ", ".join(
                f"{p[2]} {s[p[2]]['eval_ms'] / p[1]['eval_ms']:.1f}x" for p in f32 if p[2] in s and p[1]['eval_ms'] > 0) + "\n")

    trig = {l: e for l, e in C.items() if l.startswith(("alt_", "q_"))}
    if trig and "k_32" in C:
        trig = dict(trig, **{"alt_20000 (k_32)": C["k_32"]})
        print("## Break-up trigger (CPU, K = 32, M_d = 2000, last evaluation)\n")
        print("| trigger | ms / eval | 95% ellipse (m) | area (km²) | intact | arrival mean / sd (s) | P(any debris) per zone |")
        print("|---|---:|---|---:|---:|---|---|")
        for lab, e in sorted(trig.items(), key=lambda x: x[0]):
            r = e["row"]
            print(f"| {r['breakup_mode']} {float(r['breakup_value']):g} | {e['eval_ms']:.1f} | "
                  f"{fnum(r, 'deb_ell_a95_m'):.0f} x {fnum(r, 'deb_ell_b95_m'):.0f} | "
                  f"{fnum(r, 'deb_ell_area_km2'):.2f} | {100 * fnum(r, 'deb_intact_frac'):.0f} % | "
                  f"{fnum(r, 'toa_mean_s'):.1f} / {fnum(r, 'toa_sd_s'):.1f} | {r.get('p_zone_any', '')} |")
        print()

    cv = plot_convergence(C, out)
    if cv:
        ref_lab, names, table = cv
        print(f"## Convergence of the footprint statistics (reference: {ref_lab})\n")
        print("| run | K | M_d | fragments | " + " | ".join(names) + " | ms / eval |")
        print("|" + "---|" * (5 + len(names)))
        for lab, K, M, n, vals, ms in table:
            print(f"| {lab} | {K} | {M} | {n} | " + " | ".join(f"{v:.4g}" for v in vals) + f" | {ms:.1f} |")
        print("\n(P(any debris) is a per-member probability: its Monte Carlo error falls with "
              "M_d, not with K; the fragment statistics fall with M_d x K as long as the "
              "fragments of one member are not strongly correlated.)\n")

    if a.map:
        r = plot_map(a.map, cpu_rows, out)
        if r:
            n, ah, ae = r
            print(f"## Footprint map ({a.map})\n\n{n} fragments; area of the 95 % convex hull "
                  f"{ah:.2f} km², of the 95 % ellipse {ae:.2f} km².\n")
    print(f"Figures: {out}_threads.png, {out}_cost.png, {out}_convergence.png"
          + (f", {out}_map.png" if a.map else ""))


if __name__ == "__main__":
    main()
