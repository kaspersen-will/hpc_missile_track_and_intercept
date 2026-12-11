#!/usr/bin/env python3
"""Sensor-placement study: tables and figures (slurm/placement_*.sh).

usage:
  python3 scripts/plot_placement.py --sweep results/placement_sweep_<S>.csv \
      [--refine results/placement_refine_<R>.csv] \
      [--scaling results/placement_scaling_<C>.csv] [--multinode results/placement_multinode_<M>.csv] \
      [--out results/placement_<S>] > results/placement_<S>_table.md

Files next to the sweep CSV are found by name: <sweep>_sur.csv (layouts +
surrogate), <sweep>_random_sur.csv, <sweep>_summary.csv; <refine>_1e6.csv.

Figures (--out PREFIX):
  _landscape_rmse.png    PF mean position RMSE over (u, rho), one panel per (phi, v)
  _landscape_impact.png  PF mean impact-footprint spread, same layout
  _landscape_crlb.png    Cramer-Rao bound, same layout (what the surrogate sees)
  _map.png               ground track, impact, default and best layouts
  _surrogate.png         surrogate vs PF: bound vs PF RMSE, footprint bound vs spread
  _random.png            random candidates: surrogate-best vs control, PF RMSE
  _scaling.png           runs/hour and farm efficiency vs cores (1 and 2 nodes)
Tables (stdout, markdown): best layouts (mean +- 95% CI, paired difference
vs the default layout and vs the best), constrained best, ranking agreement,
1e5 vs 1e6, throughput, core-hour extrapolation for the EuroHPC plan.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (fixed order) and text inks.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"                      # one hue, light -> dark = larger value
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight"})

PSI = math.atan2(-150.0, 2500.0)
HOME_KM = 60.0                     # "home territory": every radar within 60 km of the defended point

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042, 40: 2.021, 60: 2.000,
       120: 1.980, 10 ** 9: 1.960}


def t95(df):
    if df < 1:
        return float("nan")
    ks = sorted(T95)
    for a, b in zip(ks, ks[1:]):
        if a <= df <= b:
            return T95[a] + (T95[b] - T95[a]) * (1 / a - 1 / df) / (1 / a - 1 / b)
    return 1.96


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (x.mean() if n else float("nan")), float("nan"), float("nan")
    sd = x.std(ddof=1)
    return x.mean(), sd, t95(n - 1) * sd / math.sqrt(n)


def rank(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a), dtype=float)
    for v in np.unique(a):                  # average ranks for ties
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def kendall(a, b):
    a, b = np.asarray(a), np.asarray(b)
    s = np.sign(a[:, None] - a[None, :]) * np.sign(b[:, None] - b[None, :])
    n = len(a)
    return float(s.sum() / (n * (n - 1))) if n > 1 else float("nan")


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def positions(s):
    return [tuple(float(v) for v in p.split(",")[:2]) for p in s.split(";") if p]


def sibling(path, suffix):
    p = path[:-4] + suffix
    return p if os.path.exists(p) else None


# ------------------------------------------------------------------ data
def load(args):
    lay = {r["layout_id"]: r for r in read(sibling(args.sweep, "_sur.csv"))}
    for r in lay.values():
        r["pos"] = positions(r["positions"])
        r["home"] = all(math.hypot(x, y) <= HOME_KM * 1e3 for x, y in r["pos"])
    rows = [r for r in read(args.sweep) if r["rc"] == "0" and r["rmse_pos_m"]]
    if args.refine:
        rows += [r for r in read(args.refine) if r["rc"] == "0" and r["rmse_pos_m"]]
    runs = defaultdict(dict)                 # layout -> seed -> row
    for r in rows:
        runs[r["layout_id"]][int(r["seed"])] = r
    stats = {}
    for k, d in runs.items():
        if k not in lay:
            continue
        def col(c):
            return np.array([fnum(d[s][c]) for s in sorted(d)])
        m, sd, h = ci(col("rmse_pos_m"))
        stats[k] = dict(n=len(d), rmse=m, rmse_sd=sd, rmse_ci=h,
                        imp_err=np.nanmean(col("impact_err_m")), spread=np.nanmean(col("impact_spread_m")),
                        spread_ci=ci(col("impact_spread_m"))[2], final=np.nanmean(col("final_pos_err_m")),
                        deadline=np.nanmean(col("deadline_frac")), run_s=np.nanmean(col("run_s")))
    return lay, runs, stats


def paired(runs, a, b, col="rmse_pos_m"):
    """mean +- CI of (a - b) over the seeds both have (common random numbers)."""
    s = sorted(set(runs[a]) & set(runs[b]))
    d = [fnum(runs[a][x][col]) - fnum(runs[b][x][col]) for x in s]
    m, _, h = ci(d)
    return m, h, len(s)


# ------------------------------------------------------------------ tables
def fmt_ci(m, h, nd=1):
    return f"{m:.{nd}f} ± {h:.{nd}f}" if math.isfinite(h) else f"{m:.{nd}f}"


def describe(r):
    if r["group"] == "grid":
        return f"u={float(r['u_km']):g} v={float(r['v_km']):g} ρ={float(r['rho_km']):g} φ={float(r['phi_deg']):g}"
    if r["group"] == "ref":
        return f"default {r['n_radars']}-radar 40 km ring"
    return f"centroid u={float(r['u_km']):.0f} v={float(r['v_km']):.0f}, mean radius {float(r['rho_km']):.0f}"


def table_best(lay, runs, stats, ref="ref3", top=10, min_n=1):
    out = []
    cand = [k for k in stats if stats[k]["n"] >= min_n and lay[k]["n_radars"] == lay[ref]["n_radars"]]
    best = sorted(cand, key=lambda k: stats[k]["rmse"])
    b0 = best[0] if best else None

    def row(i, k):
        s, r = stats[k], lay[k]
        dr = paired(runs, k, ref) if ref in runs else (float("nan"),) * 3
        db = paired(runs, k, b0) if k != b0 else (0.0, float("nan"), s["n"])
        return (f"| {i} | {k} | {r['group']} | {describe(r)} | {s['n']} | {fmt_ci(s['rmse'], s['rmse_ci'])} "
                f"| {s['rmse_sd']:.1f} | {fmt_ci(dr[0], dr[1])} | {fmt_ci(db[0], db[1])} | {s['final']:.1f} "
                f"| {s['imp_err']:.0f} | {fmt_ci(s['spread'], s['spread_ci'], 0)} | {fnum(r['crlb_rmse_m']):.1f} "
                f"| {fnum(r['crlb_impact_m']):.0f} |")
    hdr = ("| # | layout | group | parameters (km, deg) | seeds | RMSE mean ± 95% CI (m) | sd | Δ vs "
           f"{ref} (paired) | Δ vs #1 (paired) | final err | impact err | footprint spread ± CI | CRLB RMSE | CRLB footprint |")
    out += [hdr, "|" + "---|" * 14]
    for i, k in enumerate(best[:top], 1):
        out.append(row(i, k))
    for k in sorted(k for k in stats if lay[k]["group"] == "ref"):
        out.append(row("ref", k))
    return out, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--refine")
    ap.add_argument("--scaling")
    ap.add_argument("--multinode")
    ap.add_argument("--out")
    args = ap.parse_args()
    out = args.out or args.sweep[:-4].replace("placement_sweep_", "placement_")
    lay, runs, stats = load(args)
    P = print

    P(f"# Sensor placement: {os.path.basename(args.sweep)}"
      + (f" + {os.path.basename(args.refine)}" if args.refine else "") + "\n")
    nruns = sum(len(d) for d in runs.values())
    groups = defaultdict(int)
    for k in stats:
        groups[lay[k]["group"]] += 1
    P(f"{nruns} tracker runs over {len(stats)} layouts ({', '.join(f'{g} {n}' for g, n in sorted(groups.items()))}).")
    P("RMSE = position RMSE over the 200 tracked updates (m). Δ columns are paired over common seeds "
      "(same seeds for every layout); a CI that excludes 0 is a significant difference.\n")

    P("## Best layouts (3 radars), position RMSE\n")
    lines, best = table_best(lay, runs, stats)
    P("\n".join(lines))
    home = [k for k in best if lay[k]["home"]]
    P(f"\n## Best layouts with every radar within {HOME_KM:.0f} km of the defended point\n")
    P("(the unconstrained optimum puts the radars under the observed part of the flight, 70-120 km uprange; "
      "this is the answer when the radars must stay on home ground)\n")
    if home:
        P("| # | layout | parameters | seeds | RMSE ± CI | Δ vs ref3 | footprint spread | CRLB |")
        P("|---|---|---|---|---|---|---|---|")
        for i, k in enumerate(home[:5], 1):
            s, d = stats[k], paired(runs, k, "ref3")
            P(f"| {i} | {k} | {describe(lay[k])} | {s['n']} | {fmt_ci(s['rmse'], s['rmse_ci'])} "
              f"| {fmt_ci(d[0], d[1])} | {s['spread']:.0f} | {fnum(lay[k]['crlb_rmse_m']):.1f} |")

    P("\n## Secondary objective: impact-footprint spread (m)\n")
    by_sp = sorted((k for k in stats if lay[k]["n_radars"] == "3"), key=lambda k: stats[k]["spread"])
    P("| # | layout | parameters | seeds | spread ± CI | impact err | RMSE |")
    P("|---|---|---|---|---|---|---|")
    for i, k in enumerate(by_sp[:5], 1):
        s = stats[k]
        P(f"| {i} | {k} | {describe(lay[k])} | {s['n']} | {fmt_ci(s['spread'], s['spread_ci'], 0)} "
          f"| {s['imp_err']:.0f} | {s['rmse']:.1f} |")

    # ---------------------------------------------------------- surrogate vs PF
    ks = [k for k in stats if math.isfinite(fnum(lay[k]["crlb_rmse_m"]))]
    pf = np.array([stats[k]["rmse"] for k in ks])
    sur = np.array([fnum(lay[k]["crlb_rmse_m"]) for k in ks])
    gd = np.array([fnum(lay[k]["gdop_mid_m"]) for k in ks])
    sp_pf = np.array([stats[k]["spread"] for k in ks])
    sp_sur = np.array([fnum(lay[k]["crlb_impact_m"]) for k in ks])
    P("\n## Surrogate (Cramér-Rao bound) vs particle filter\n")
    P(f"{len(ks)} layouts. Rank agreement with the PF mean (1 = same order):\n")
    P("| surrogate | vs PF | Spearman ρ | Kendall τ | PF / bound (median, range) |")
    P("|---|---|---|---|---|")
    ratio = pf / sur
    P(f"| CRLB position RMSE | RMSE | {spearman(sur, pf):.3f} | {kendall(sur, pf):.3f} "
      f"| {np.median(ratio):.2f} ({ratio.min():.2f}-{ratio.max():.2f}) |")
    fin = np.isfinite(gd)
    P(f"| static GDOP, mid-track | RMSE | {spearman(gd[fin], pf[fin]):.3f} | {kendall(gd[fin], pf[fin]):.3f} | - |")
    r2 = sp_pf / sp_sur
    P(f"| CRLB footprint | footprint spread | {spearman(sp_sur, sp_pf):.3f} | {kendall(sp_sur, sp_pf):.3f} "
      f"| {np.median(r2):.2f} ({r2.min():.2f}-{r2.max():.2f}) |")
    P("\nPruning: if only the surrogate's best q% of these layouts had been run with the PF, how many of "
      "the PF's 10 best would have been kept?\n")
    P("| q | layouts run | PF top-10 kept | PF best kept |")
    P("|---|---|---|---|")
    order_s = [ks[i] for i in np.argsort(sur)]
    pf_top = set(ks[i] for i in np.argsort(pf)[:10])
    pf_best = ks[int(np.argmin(pf))]
    for q in (5, 10, 20, 30, 50):
        m = max(1, int(round(len(ks) * q / 100)))
        kept = set(order_s[:m])
        P(f"| {q}% | {m} | {len(pf_top & kept)}/{min(10, len(ks))} | {'yes' if pf_best in kept else 'no'} |")
    need = max(order_s.index(k) for k in pf_top) + 1
    P(f"\nThe surrogate's best {need} of {len(ks)} ({100 * need / len(ks):.0f}%) contain all of the PF top 10.")

    rs = [k for k in stats if lay[k]["group"].startswith("random_")]
    if rs:
        P("\n## Random candidates: surrogate-pruned vs chance\n")
        rsur = sibling(args.sweep, "_random_sur.csv")
        if rsur:
            allr = np.array([fnum(r["crlb_rmse_m"]) for r in read(rsur)])
            P(f"{len(allr)} random 3-radar layouts, bound computed for all (median {np.nanmedian(allr):.1f} m, "
              f"best {np.nanmin(allr):.1f} m).\n")
        P("| group | layouts | PF RMSE median | best | worst |")
        P("|---|---|---|---|---|")
        for g in ("random_sbest", "random_ctrl"):
            v = np.array([stats[k]["rmse"] for k in rs if lay[k]["group"] == g])
            if len(v):
                P(f"| {g} | {len(v)} | {np.median(v):.1f} | {v.min():.1f} | {v.max():.1f} |")
        gb = [stats[k]["rmse"] for k in stats if lay[k]["group"] == "grid"]
        if gb:
            P(f"| grid (for comparison) | {len(gb)} | {np.median(gb):.1f} | {min(gb):.1f} | {max(gb):.1f} |")

    # ---------------------------------------------------------- 1e6
    if args.refine and sibling(args.refine, "_1e6.csv"):
        P("\n## Does the ranking hold at 1e6 particles? (seeds 1-12)\n")
        r6 = defaultdict(dict)
        for r in read(sibling(args.refine, "_1e6.csv")):
            if r["rc"] == "0" and r["rmse_pos_m"]:
                r6[r["layout_id"]][int(r["seed"])] = r
        P("| layout | RMSE 1e5 (same seeds) | RMSE 1e6 | spread 1e5 | spread 1e6 | rank 1e5 | rank 1e6 |")
        P("|---|---|---|---|---|---|---|")
        res = []
        for k, d in r6.items():
            s = sorted(d)
            a = ci([fnum(runs[k][x]["rmse_pos_m"]) for x in s if x in runs[k]])
            b = ci([fnum(d[x]["rmse_pos_m"]) for x in s])
            sa = np.mean([fnum(runs[k][x]["impact_spread_m"]) for x in s if x in runs[k]])
            sb = np.mean([fnum(d[x]["impact_spread_m"]) for x in s])
            res.append((k, a, b, sa, sb))
        ra = rank([x[1][0] for x in res])
        rb = rank([x[2][0] for x in res])
        for i, (k, a, b, sa, sb) in enumerate(res):
            P(f"| {k} | {fmt_ci(a[0], a[2])} | {fmt_ci(b[0], b[2])} | {sa:.0f} | {sb:.0f} | {ra[i] + 1:.0f} | {rb[i] + 1:.0f} |")

    # ---------------------------------------------------------- figures
    fig_landscape(lay, stats, "rmse", "PF position RMSE (m), mean over seeds", out + "_landscape_rmse.png")
    fig_landscape(lay, stats, "spread", "PF impact-footprint spread (m), mean over seeds", out + "_landscape_impact.png")
    fig_landscape(lay, stats, "crlb", "Cramér-Rao bound on position RMSE (m)", out + "_landscape_crlb.png")
    fig_map(lay, stats, best, home, out + "_map.png")
    fig_surrogate(ks, lay, sur, pf, sp_sur, sp_pf, out + "_surrogate.png")
    if rs:
        fig_random(lay, stats, out + "_random.png")

    # ---------------------------------------------------------- throughput
    summ = []
    for p in (args.scaling, args.multinode):
        if p:
            summ += read(p)
    prod = sibling(args.sweep, "_summary.csv")
    prod_rows = read(prod) if prod else []
    if summ:
        scaling_tables(summ, out + "_scaling.png")
    extrapolate(summ, prod_rows, nruns)


def fig_landscape(lay, stats, what, title, path):
    g = [k for k in stats if lay[k]["group"] == "grid"]
    if not g:
        return
    us = sorted({float(lay[k]["u_km"]) for k in g})
    rs = sorted({float(lay[k]["rho_km"]) for k in g})
    vs = sorted({float(lay[k]["v_km"]) for k in g})
    ps = sorted({float(lay[k]["phi_deg"]) for k in g})
    val = {}
    for k in g:
        r = lay[k]
        v = stats[k]["rmse"] if what == "rmse" else stats[k]["spread"] if what == "spread" else fnum(r["crlb_rmse_m"])
        val[(float(r["u_km"]), float(r["rho_km"]), float(r["v_km"]), float(r["phi_deg"]))] = v
    allv = np.array([v for v in val.values() if math.isfinite(v)])
    vmin, vmax = np.percentile(allv, 1), np.percentile(allv, 95)
    fig, axs = plt.subplots(len(ps), len(vs), figsize=(3.4 * len(vs) + 1, 2.6 * len(ps) + 0.6),
                            squeeze=False, sharex=True, sharey=True)
    best = min(val, key=lambda q: val[q] if math.isfinite(val[q]) else 1e30)
    for i, ph in enumerate(ps):
        for j, v in enumerate(vs):
            ax = axs[i][j]
            Z = np.array([[val.get((u, r, v, ph), np.nan) for u in us] for r in rs])
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=SEQ, vmin=vmin, vmax=vmax,
                           extent=(-0.5, len(us) - 0.5, -0.5, len(rs) - 0.5))
            ax.grid(False)
            for a in range(len(rs)):
                for b in range(len(us)):
                    z = Z[a, b]
                    if math.isfinite(z):
                        dark = (z - vmin) / (vmax - vmin + 1e-12) > 0.55
                        ax.text(b, a, f"{z:.0f}", ha="center", va="center", fontsize=6,
                                color="#ffffff" if dark else INK)
            if best[2] == v and best[3] == ph:
                ax.add_patch(plt.Rectangle((us.index(best[0]) - 0.5, rs.index(best[1]) - 0.5), 1, 1,
                                           fill=False, ec=C[1], lw=2))
            ax.set_xticks(range(len(us)), [f"{u:g}" for u in us], fontsize=7)
            ax.set_yticks(range(len(rs)), [f"{r:g}" for r in rs], fontsize=7)
            ax.set_title(f"v = {v:g} km, φ = {ph:g}°", fontsize=8)
            if j == 0:
                ax.set_ylabel("ρ: ring radius (km)")
    fig.supxlabel("u: ring centre along the ground track (km from the defended point, < 0 = uprange)", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.8, label=title.split(",")[0])
    fig.suptitle(title + " — orange box: best; tracked flight u ≈ -120…-70 km, impact u ≈ +35 km", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_map(lay, stats, best, home, path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    # truth ground track (straight line in this model: no cross-wind), tracked part and continuation
    u = np.array([-120.0, -70.0, 34.9])
    ax.plot(u[:2], [10, 7.0], color=INK, lw=2.5, label="tracked flight (20 s, 70→52 km alt.)")
    ax.plot(u[1:], [7.0, 0.7], color=INK2, lw=1.2, ls="--", label="unobserved continuation")
    ax.plot(34.9, 0.7, marker="x", color=INK, ms=9, mew=2, ls="none", label="true impact")
    ax.plot(0, 0, marker="*", color=INK2, ms=10, ls="none", label="defended point")
    ax.add_patch(plt.Circle((0, 0), HOME_KM, fill=False, ls=":", ec=INK2, lw=1))
    ax.text(0, -HOME_KM - 6, f"{HOME_KM:.0f} km home zone", ha="center", color=INK2, fontsize=7)
    sets = [("ref3", "default (ref3)", C[0], "o")]
    if best:
        sets.append((best[0], f"best overall ({best[0]})", C[1], "^"))
    if home and home[0] != best[0]:
        sets.append((home[0], f"best in home zone ({home[0]})", C[2], "s"))
    for k, lab, col, mk in sets:
        if k not in lay:
            continue
        xy = np.array(lay[k]["pos"]) / 1e3
        s = stats.get(k)
        ax.plot(xy[:, 0], xy[:, 1], marker=mk, ms=9, ls="none", color=col, mec="#ffffff", mew=1.5,
                label=f"{lab}: {s['rmse']:.1f} m RMSE" if s else lab)
    ax.set_aspect("equal")
    ax.set_xlabel("x east (km)")
    ax.set_ylabel("y north (km)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_title("Radar layouts and the target's ground track", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_surrogate(ks, lay, sur, pf, sp_sur, sp_pf, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    groups = sorted({lay[k]["group"] for k in ks}, key=lambda g: ["grid", "ref", "random_sbest", "random_ctrl"].index(g)
                    if g in ["grid", "ref", "random_sbest", "random_ctrl"] else 9)
    for ax, x, y, xl, yl in ((axs[0], sur, pf, "CRLB position RMSE (m)", "PF position RMSE, mean (m)"),
                             (axs[1], sp_sur, sp_pf, "CRLB footprint spread (m)", "PF footprint spread, mean (m)")):
        for gi, g in enumerate(groups):
            m = np.array([lay[k]["group"] == g for k in ks])
            ax.plot(x[m], y[m], "o", ms=4 if g == "grid" else 7, color=C[gi], mec="#ffffff", mew=0.6,
                    alpha=0.85, ls="none", label=g)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--", label="PF = bound")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            a.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"Spearman ρ = {spearman(x, y):.2f}, Kendall τ = {kendall(x, y):.2f}", fontsize=9)
    axs[0].legend(fontsize=8)
    fig.suptitle("Surrogate (Cramér-Rao bound along the truth) vs particle-filter Monte Carlo, one point per layout",
                 fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_random(lay, stats, path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    gs = [("grid", "grid family"), ("random_sbest", "random, surrogate-best"), ("random_ctrl", "random, control")]
    data, labels = [], []
    for g, lab in gs:
        v = [stats[k]["rmse"] for k in stats if lay[k]["group"] == g]
        if v:
            data.append(v)
            labels.append(f"{lab}\n(n={len(v)})")
    ax.boxplot(data, vert=False, widths=0.5, medianprops=dict(color=C[1], lw=2),
               boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
               flierprops=dict(marker="o", ms=3, mec=INK2))
    for i, v in enumerate(data, 1):
        ax.plot(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), "o",
                ms=3, color=C[0], alpha=0.5, ls="none")
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlabel("PF position RMSE, mean over seeds (m)")
    ax.set_title("Does surrogate pruning pick better layouts than chance?", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def med(xs):
    return float(np.median(xs)) if xs else float("nan")


def scaling_tables(summ, path):
    P = print
    thr = [r for r in summ if r["label"].startswith("thr_")]
    agg = defaultdict(list)
    for r in thr:
        agg[(int(r["nodes"]), int(r["threads_per_run"]), int(r["cores"]))].append(r)
    base = med([float(r["runs_per_hour"]) for r in agg.get((1, 1, 1), [])])
    P("\n## Task-farm throughput (runs of 1e5 particles, 200 updates)\n")
    P(f"Efficiency = runs/hour / (cores x runs/hour of 1 core, 1 thread = {base:.0f}). "
      "Busy = time inside tracker runs / (workers x makespan): 1 - busy is farm overhead + tail. Medians over repeats.\n")
    P("| nodes | threads/run | cores | ranks | runs | makespan (s) | runs/hour | runs/h/core | efficiency | busy | core-s/run |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(agg):
        rr = agg[key]
        rph = med([float(r["runs_per_hour"]) for r in rr])
        P(f"| {key[0]} | {key[1]} | {key[2]} | {rr[0]['ranks']} | {rr[0]['tasks']} "
          f"| {med([float(r['makespan_s']) for r in rr]):.1f} | {rph:.0f} | {rph / key[2]:.0f} "
          f"| {rph / (key[2] * base):.0%} | {med([float(r['busy_frac']) for r in rr]):.0%} "
          f"| {med([float(r['core_s_per_run']) for r in rr]):.2f} |")
    cost = [r for r in summ if r["label"].startswith("cost1e6")]
    if cost:
        P("\nN = 1e6 cost probe (full node, 2 runs per worker):\n")
        P("| threads/run | cores | runs | runs/hour | core-s/run | mean run (s) |")
        P("|---|---|---|---|---|---|")
        for r in cost:
            P(f"| {r['threads_per_run']} | {r['cores']} | {r['tasks']} | {float(r['runs_per_hour']):.0f} "
              f"| {float(r['core_s_per_run']):.1f} | {float(r['mean_run_s']):.1f} |")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    tps = sorted({k[1] for k in agg})
    for n in sorted({k[0] for k in agg}):
        for i, t in enumerate(tps):
            ks = sorted(k for k in agg if k[0] == n and k[1] == t)
            if not ks:
                continue
            c = np.array([k[2] for k in ks])
            rph = np.array([med([float(r["runs_per_hour"]) for r in agg[k]]) for k in ks])
            sty = dict(color=C[i], lw=2, marker="o" if n == 1 else "s", ms=8, mec="#ffffff", mew=1.2,
                       ls="-" if n == 1 else "--", label=f"{t} thread{'s' if t > 1 else ''}/run, {n} node{'s' if n > 1 else ''}")
            axs[0].plot(c, rph, **sty)
            axs[1].plot(c, rph / (c * base), **sty)
    cmax = max(k[2] for k in agg)
    xs = np.array([1, cmax])
    axs[0].plot(xs, xs * base, color=INK2, lw=1, ls=":", label="ideal (1-core rate x cores)")
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("physical cores")
    axs[0].set_ylabel("tracker runs per hour")
    axs[1].set_xscale("log", base=2)
    axs[1].set_xlabel("physical cores")
    axs[1].set_ylabel("efficiency vs 1 core, 1 thread")
    axs[1].set_ylim(0, 1.1)
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for a in axs:
        a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    axs[0].legend(fontsize=7)
    fig.suptitle("Placement task farm: throughput and efficiency (median over repeats)", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def extrapolate(summ, prod_rows, nruns):
    P = print
    P("\n## Core-hours for the EuroHPC plan\n")
    thr = [r for r in summ if r["label"].startswith("thr_")]
    full = [r for r in thr if int(r["cores"]) == max(int(x["cores"]) for x in thr)] if thr else []
    best = max(full, key=lambda r: float(r["runs_per_hour"])) if full else None
    c5 = None
    if prod_rows:
        c5 = float(prod_rows[0]["core_s_per_run"])
        P(f"Measured, production sweep: {prod_rows[0]['tasks']} runs, {float(prod_rows[0]['runs_per_hour']):.0f} runs/hour "
          f"on {prod_rows[0]['cores']} cores, busy {float(prod_rows[0]['busy_frac']):.0%}, "
          f"**{c5:.2f} core-s per run** (1e5 particles, farm overhead included).")
    elif best:
        c5 = float(best["core_s_per_run"])
        P(f"Measured (scaling job, {best['cores']} cores, {best['threads_per_run']} thread/run): {c5:.2f} core-s per run.")
    cost = [r for r in summ if r["label"].startswith("cost1e6")]
    c6 = min((float(r["core_s_per_run"]) for r in cost), default=None)
    if c6:
        P(f"Measured, N = 1e6: **{c6:.1f} core-s per run** (full node, best threads/run).")
    if c5 is None:
        P("(no throughput data yet)")
        return
    if c6 is None:
        c6 = c5 * 51.067 / 6.882          # job 34211, 1 thread: 1e6 / 1e5 time ratio
        P(f"N = 1e6 not measured here: {c6:.1f} core-s per run from the 1e5 value x 7.4 (job 34211, 1 thread).")
    eff2 = [float(r["busy_frac"]) for r in thr if int(r["nodes"]) == 2 and int(r["cores"]) == max(int(x["cores"]) for x in thr)]
    eff = min(eff2) if eff2 else 0.95
    src = "lowest busy fraction measured on 2 nodes at full width" if eff2 else "assumed, no 2-node data given"
    P(f"\nRadar count scales the cost by ≈ 1 + 0.062 (R - 3) (weight stage, job 34211: 6 radars 1.19x, 12 radars 1.55x). "
      f"Farm efficiency at scale: {eff:.0%} ({src}). The master is one thread handling one ~0.3 kB message per run; "
      "with runs of seconds that is ~10^3 messages/s at 10^4 ranks (estimate, see REPRODUCE.md). "
      "Surrogate: ~0.2 ms per layout, negligible.\n")
    P("| scenario | layouts | seeds | trajectories | radars | particles | runs | core-hours | node-hours (128-core nodes) |")
    P("|---|---|---|---|---|---|---|---|---|")

    def f(R):
        return 1 + 0.062 * (R - 3)

    def ch(x):
        return f"{x:,.0f}" if x >= 10 else f"{x:.2f}"
    scen = [
        ("this study (sweep + refine, measured rate)", "-", "-", 1, "3", "1e5", nruns, nruns * c5 / eff),
        ("same grid, 100 seeds, 1e6", 487, 100, 1, "3", "1e6", 487 * 100, 487 * 100 * c6 / eff),
        ("realistic: R = 3..8, 2000 pruned layouts per R, 50 seeds, 20 threat trajectories, 1e6",
         12000, 50, 20, "3-8", "1e6", 12000 * 50 * 20,
         sum(2000 * 50 * 20 * c6 * f(R) for R in range(3, 9)) / eff),
        ("same at 1e5 particles (if the 1e5 ranking holds, cf. 1e6 table)", 12000, 50, 20, "3-8", "1e5",
         12000 * 50 * 20, sum(2000 * 50 * 20 * c5 * f(R) for R in range(3, 9)) / eff),
    ]
    for name, L, K, T, R, N, runs, cs in scen:
        P(f"| {name} | {L} | {K} | {T} | {R} | {N} | {runs:,} | {ch(cs / 3600)} | {ch(cs / 3600 / 128)} |")


if __name__ == "__main__":
    main()
