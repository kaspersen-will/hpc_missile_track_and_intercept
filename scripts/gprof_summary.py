#!/usr/bin/env python3
"""Summarise the gprof profiles written by slurm/prof_gprof.sh.

usage: python3 scripts/gprof_summary.py results/gprof_<jobid>.csv > results/gprof_<jobid>_summary.md

Reads the pf_track rows (labels <build>_<size>, builds plain / pg_O3 /
pg_noinline) and, next to the CSV, gprof_<jobid>_<build>_<size>_flat.txt and
..._callgraph.txt. Prints markdown:
  1. -pg overhead and how much of the wall time gprof actually sampled;
  2. top functions of every flat profile, each tagged with the tracker stage
     it belongs to;
  3. pg_noinline call graph: inclusive time of the stage-level functions and
     rk4 split by caller (predict = main, impact = propagate_to_ground).
Standard library only (runs inside the job without the matplotlib module).
"""
import csv
import re
import sys
from pathlib import Path

TOP = 12

# function name (regex on the symbol) -> where it is called from in pf_track.c
STAGE = [
    (r"^main$", "main: stage loops inlined into it (predict/weight/resample bodies, reductions)"),
    (r"^rk4$|^deriv$", "physics: predict (1 RK4 step/particle) + impact (RK4 to the ground)"),
    (r"^propagate_to_ground$", "impact ensemble"),
    (r"^measure$|^wrap_pi$", "weight (3 radars x range/az/el)"),
    (r"^gauss$|^u01$|^mix64$|^rng_key$", "RNG: predict noise, roughening, init"),
    (r"^build_cdf$|^resample_systematic$", "resample"),
    (r"atan2", "libm: weight (az/el angles)"),
    (r"(^|_)(exp|log)", "libm: deriv (air density), Box-Muller, log-weights"),
    (r"(^|_)(cos|sin|sincos)", "libm: Box-Muller (RNG)"),
    (r"sqrt|hypot", "libm: speed, range"),
    (r"mcount|gmon|profil|_mcleanup|__aarch64_cas", "gprof instrumentation overhead"),
    (r"^(__)?mem(cpy|move|set)", "memcpy (State copies, propagate_to_ground)"),
]


def stage_of(name):
    for pat, tag in STAGE:
        if re.search(pat, name):
            return tag
    return ""


def parse_flat(path):
    """-> (rows [(pct, self_s, calls or '', name)], sample period s, total self s)"""
    rows, period = [], None
    for line in Path(path).read_text().splitlines():
        m = re.search(r"Each sample counts as ([0-9.eE+-]+) seconds", line)
        if m:
            period = float(m.group(1))
        f = line.split()
        if len(f) >= 4 and re.fullmatch(r"[0-9.]+", f[0]) and re.fullmatch(r"[0-9.]+", f[1]):
            name = " ".join(f[6:]) if len(f) >= 7 else " ".join(f[3:])
            calls = f[3] if len(f) >= 7 else ""
            rows.append((float(f[0]), float(f[2]), calls, name))
    return rows, period, sum(r[1] for r in rows)


def parse_callgraph(path):
    """-> {name: (self, children, called)}, {name: [(parent, self, children, called)]}"""
    prim, parents, pending = {}, {}, []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("---"):
            pending = []
            continue
        m = re.match(r"^\[(\d+)\]\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)?\s*(.*?)\s*\[\d+\]\s*$", line)
        if m:
            called, name = m.group(5) or "", m.group(6)
            if called and not re.match(r"^[0-9+]+$", called):  # no call count: shifted columns
                name, called = (called + " " + name).strip(), ""
            prim[name] = (float(m.group(3)), float(m.group(4)), called)
            parents[name] = pending
            pending = []
            continue
        m = re.match(r"^\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)\s+(.*?)\s*\[\d+\]\s*$", line)
        if m:  # parent (before the primary line) or child (after) of an entry
            pending.append((m.group(4), float(m.group(1)), float(m.group(2)), m.group(3)))
    return prim, parents


def main(csv_path):
    csv_path = Path(csv_path)
    stem = csv_path.stem  # gprof_<jobid>
    rows = {r["label"]: r for r in csv.DictReader(open(csv_path))}
    sizes = []
    for lab in rows:
        s = lab.rsplit("_", 1)[1]
        if s not in sizes:
            sizes.append(s)

    print(f"# gprof profile of the serial build ({stem})\n")
    print("Serial build (no `-fopenmp`), 1 core, `--steps %s --ensemble %s --seed %s`. "
          "Stage times are pf_track's own timers from the same run.\n"
          % tuple(next(iter(rows.values()))[k] for k in ("steps", "ensemble", "seed")))

    print("## Overhead and coverage\n")
    print("| N | build | t_total (s) | vs plain | predict / weight / resample / impact (s) | "
          "gprof sampled (s) | sampled / t_total |")
    print("|---|---|---|---|---|---|---|")
    for s in sizes:
        plain = rows.get(f"plain_{s}")
        for b in ("plain", "pg_O3", "pg_noinline"):
            r = rows.get(f"{b}_{s}")
            if not r:
                continue
            tt = float(r["t_total"])
            rel = f"{tt / float(plain['t_total']):.2f}x" if plain else "-"
            st = " / ".join(f"{float(r[k]):.2f}" for k in ("t_predict", "t_weight", "t_resample", "t_impact"))
            flat = csv_path.with_name(f"{stem}_{b}_{s}_flat.txt")
            if b != "plain" and flat.exists():
                _, _, tot = parse_flat(flat)
                samp, cov = f"{tot:.2f}", f"{100 * tot / tt:.0f}%"
            else:
                samp = cov = "-"
            print(f"| {s} | {b} | {tt:.2f} | {rel} | {st} | {samp} | {cov} |")
    print("\n`sampled / t_total` below 100% means samples were lost: gprof's histogram only "
          "covers the executable's own code, so time in shared libraries (all of libm if the "
          "`-static` link failed, see the job log) and in the kernel (page faults, the "
          "clock_gettime vDSO) is not counted. t_total excludes setup (truth, measurements), "
          "which gprof does sample, so >100% is possible at small N.\n")

    for b, what in (("pg_O3", "as measured (-O3, small functions inlined into main)"),
                    ("pg_noinline", "-O3 -fno-inline (each function keeps its symbol)")):
        for s in sizes:
            flat = csv_path.with_name(f"{stem}_{b}_{s}_flat.txt")
            if not flat.exists():
                continue
            fr, period, tot = parse_flat(flat)
            print(f"## Flat profile: {b}, N = {s} ({what})\n")
            print(f"Sample period {period} s, {tot:.2f} s sampled.\n")
            print("| # | function | % time | self (s) | calls | belongs to |")
            print("|---|---|---|---|---|---|")
            for i, (pct, self_s, calls, name) in enumerate(fr[:TOP], 1):
                print(f"| {i} | `{name}` | {pct:.1f} | {self_s:.2f} | {calls or '-'} | {stage_of(name)} |")
            libm = sum(r[1] for r in fr if stage_of(r[3]).startswith("libm"))
            print(f"\nlibm functions in total: {libm:.2f} s = {100 * libm / tot if tot else 0:.0f}% of sampled time.\n")

    for s in sizes:
        cg = csv_path.with_name(f"{stem}_pg_noinline_{s}_callgraph.txt")
        if not cg.exists():
            continue
        prim, parents = parse_callgraph(cg)
        print(f"## Call graph (pg_noinline, N = {s}): inclusive time = self + children\n")
        print("| function | self (s) | children (s) | inclusive (s) | calls | stage |")
        print("|---|---|---|---|---|---|")
        for fn in ("main", "propagate_to_ground", "rk4", "deriv", "measure", "gauss",
                   "build_cdf", "resample_systematic"):
            if fn in prim:
                se, ch, called = prim[fn]
                print(f"| `{fn}` | {se:.2f} | {ch:.2f} | {se + ch:.2f} | {called or '-'} | {stage_of(fn)} |")
        if "rk4" in parents and parents["rk4"]:
            print("\n`rk4` by caller (gprof splits self+children in proportion to call counts):\n")
            for par, se, ch, called in parents["rk4"]:
                role = {"main": "predict + truth", "propagate_to_ground": "impact ensemble"}.get(par, "")
                print(f"- from `{par}` ({role}): {se + ch:.2f} s, calls {called}")
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
