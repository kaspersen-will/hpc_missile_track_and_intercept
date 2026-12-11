#!/usr/bin/env python3
"""Candidate radar layouts for the sensor-placement study (src/placement_farm.c).

Frame: the defended point is the origin (as in pf_track). u is measured along
the ground-track heading of the target (psi = atan2(vy0, vx0) of the truth's
initial velocity, ~ -3.4 deg, i.e. roughly +x), v is to the left of it. The
tracked part of the flight (200 updates, 20 s) runs from u ~ -120 km to
u ~ -70 km at 70 -> 52 km altitude; the impact is at u ~ +35 km.

Subcommands (all write a layouts CSV to stdout):

  grid     the parametrised family: R radars evenly on a circle of radius rho
           centred at u*t + v*n, rotated by phi (phi = 0: one radar on the
           track axis, downrange of the centre). Default grid:
             u   = -140 .. 40 km step 20   (10)  where along the track
             v   = 0, 30, 60 km            (3)   cross-track offset
             rho = 5 10 20 30 40 60 80 km  (7)   baseline / ring radius
             phi = 0, 60 deg               (2)   triangle orientation (R=3)
           = 420 layouts, plus the reference rings (--refs).
  random   N layouts of R radars, each uniform in a box (u, v ranges).
  select   from a surrogate CSV: the best K by a column + K random others
           (the control group for "does surrogate pruning pick better
           layouts than chance").
  refine   from sweep result CSV(s): the best layouts by PF mean RMSE
           (and by mean impact spread) for a second round with more seeds.

Reference layouts (group "ref"): the default pf_track world, R radars on a
40 km ring with angle 2 pi k / R + 0.3; ref3 is bit-identical to pf_track's
default (positions printed with repr, which strtod reads back exactly).

Columns: layout_id,group,n_radars,u_km,v_km,rho_km,phi_deg,positions
"""
import argparse
import csv
import math
import random
import sys

PSI = math.atan2(-150.0, 2500.0)          # truth0 velocity heading
TX, TY = math.cos(PSI), math.sin(PSI)     # along-track unit vector
NX, NY = -TY, TX                          # left of track

FIELDS = ["layout_id", "group", "n_radars", "u_km", "v_km", "rho_km", "phi_deg", "positions"]


def pos_str(pts):
    return ";".join(f"{x!r},{y!r},0" for x, y in pts)


def uv_to_xy(u_km, v_km):
    return 1e3 * (u_km * TX + v_km * NX), 1e3 * (u_km * TY + v_km * NY)


def ring(u, v, rho, phi_deg, n):
    cx, cy = uv_to_xy(u, v)
    out = []
    for k in range(n):
        a = PSI + math.radians(phi_deg) + 2 * math.pi * k / n
        out.append((cx + 1e3 * rho * math.cos(a), cy + 1e3 * rho * math.sin(a)))
    return out


def refs(counts):
    rows = []
    for n in counts:
        pts = [(40e3 * math.cos(2 * math.pi * k / n + 0.3), 40e3 * math.sin(2 * math.pi * k / n + 0.3))
               for k in range(n)]
        rows.append(dict(layout_id=f"ref{n}", group="ref", n_radars=n, u_km=0, v_km=0, rho_km=40,
                         phi_deg=round(math.degrees(0.3 - PSI), 2), positions=pos_str(pts)))
    return rows


def floats(s):
    return [float(x) for x in s.split(",") if x.strip()]


def write(rows):
    w = csv.DictWriter(sys.stdout, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)


def cmd_grid(a):
    rows = refs([int(x) for x in a.refs.split(",")]) if a.refs else []
    i = 0
    for v in floats(a.v):
        for phi in floats(a.phi):
            for rho in floats(a.rho):
                for u in floats(a.u):
                    i += 1
                    rows.append(dict(layout_id=f"g{i:04d}", group="grid", n_radars=a.radars,
                                     u_km=u, v_km=v, rho_km=rho, phi_deg=phi,
                                     positions=pos_str(ring(u, v, rho, phi, a.radars))))
    write(rows)


def cmd_random(a):
    rng = random.Random(a.seed)
    u0, u1 = floats(a.u_range)
    v0, v1 = floats(a.v_range)
    rows = []
    for i in range(a.n):
        uv = [(rng.uniform(u0, u1), rng.uniform(v0, v1)) for _ in range(a.radars)]
        cu = sum(p[0] for p in uv) / a.radars
        cv = sum(p[1] for p in uv) / a.radars
        rho = sum(math.hypot(p[0] - cu, p[1] - cv) for p in uv) / a.radars
        rows.append(dict(layout_id=f"r{i:05d}", group="random", n_radars=a.radars,
                         u_km=round(cu, 3), v_km=round(cv, 3), rho_km=round(rho, 3), phi_deg="",
                         positions=pos_str([uv_to_xy(*p) for p in uv])))
    write(rows)


def cmd_select(a):
    rows = [r for r in csv.DictReader(open(a.surrogate)) if r["group"] == a.group]
    rows = [r for r in rows if math.isfinite(float(r[a.by]))]
    rows.sort(key=lambda r: float(r[a.by]))
    best = rows[:a.k]
    rest = rows[a.k:]
    ctrl = random.Random(a.seed).sample(rest, min(a.k, len(rest)))
    out = []
    for r in best:
        out.append({**r, "group": f"{a.group}_sbest"})
    for r in ctrl:
        out.append({**r, "group": f"{a.group}_ctrl"})
    write(out)


def cmd_refine(a):
    lay = {}
    for path in a.layouts:
        for r in csv.DictReader(open(path)):
            lay[r["layout_id"]] = r
    acc = {}
    for path in a.results:
        for r in csv.DictReader(open(path)):
            if r["rc"] != "0" or not r["rmse_pos_m"]:
                continue
            d = acc.setdefault(r["layout_id"], [[], []])
            d[0].append(float(r["rmse_pos_m"]))
            d[1].append(float(r["impact_spread_m"]))
    stats = [(k, sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1])) for k, v in acc.items()
             if len(v[0]) >= a.min_seeds and k in lay]
    pick = [k for k, _, _ in sorted(stats, key=lambda s: s[1])[:a.top]]
    for k, _, _ in sorted(stats, key=lambda s: s[2]):
        if len(pick) >= a.top + a.top_impact:
            break
        if k not in pick:
            pick.append(k)
    for k in a.always.split(","):
        if k and k in lay and k not in pick:
            pick.append(k)
    write([lay[k] for k in pick])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("grid")
    g.add_argument("--radars", type=int, default=3)
    g.add_argument("--u", default="-140,-120,-100,-80,-60,-40,-20,0,20,40")
    g.add_argument("--v", default="0,30,60")
    g.add_argument("--rho", default="5,10,20,30,40,60,80")
    g.add_argument("--phi", default="0,60")
    g.add_argument("--refs", default="3,6,12", help="reference ring sizes ('' = none)")
    r = sp.add_parser("random")
    r.add_argument("--n", type=int, default=4000)
    r.add_argument("--radars", type=int, default=3)
    r.add_argument("--u-range", default="-150,50")
    r.add_argument("--v-range", default="-60,60")
    r.add_argument("--seed", type=int, default=2026)
    s = sp.add_parser("select")
    s.add_argument("surrogate")
    s.add_argument("--group", default="random")
    s.add_argument("--by", default="crlb_rmse_m")
    s.add_argument("--k", type=int, default=32)
    s.add_argument("--seed", type=int, default=7)
    f = sp.add_parser("refine")
    f.add_argument("--layouts", nargs="+", required=True)
    f.add_argument("--results", nargs="+", required=True)
    f.add_argument("--top", type=int, default=16)
    f.add_argument("--top-impact", type=int, default=4)
    f.add_argument("--min-seeds", type=int, default=2)
    f.add_argument("--always", default="ref3")
    a = p.parse_args()
    {"grid": cmd_grid, "random": cmd_random, "select": cmd_select, "refine": cmd_refine}[a.cmd](a)


if __name__ == "__main__":
    main()
