#!/usr/bin/env python3
"""End-to-end accuracy check: GPU tracker vs the CPU tracker, same inputs.

usage: python3 scripts/check_gpu.py [--gate PRECISION] CSV [CSV ...]
  --gate fp64   only rows of that precision decide the exit status; the
                others are still printed (FP32 is an experiment, not a bug)

Rows whose `backend` column is empty / `pf_track` / `cpu-omp` are the CPU
reference; every other backend (cuda, later openacc) is checked against the
mean of the reference rows with the same particles, steps, radars,
ensemble, impact_every and seed. Exit status 1 if any check fails.

Why tolerances and not equality: the multi-threaded CPU program is itself
not run-to-run reproducible (OpenMP combines reduction partials in varying
order), and the filter carries a last-bit difference forward. Job 37988
shows the size of that effect for one seed, over 1-32 threads:
  N=1e5: RMSE 39.25-39.70 m, impact error 41-107 m, spread 567-621 m
  N=1e6: RMSE 37.94-38.12 m, impact error 59-78 m,  spread 414-437 m
With several reference rows per configuration (slurm/gpu_cuda.sh runs
pf_track at 1, 2, 4 and all threads) a metric passes if the GPU value lies
inside the CPU's own [min, max] band widened by the tolerance on both sides:
for seed 1, N=1e5 the CPU alone spans n_resample 50-60 and spread 480-580 m,
more than the fixed tolerances (a single CPU row failed a correct back end).
With one reference row this is the plain |GPU - CPU| <= tolerance test.
The tolerances below cover that band with some margin; a real bug (wrong
weights, wrong resampling, wrong RNG stream) moves RMSE by tens of percent
or makes the filter diverge. The bit-level comparison of every stage is
pf_track_cuda --selftest, which runs before this in slurm/gpu_cuda.sh.

Standard library only (runs with the system python3, no modules needed).
"""
import csv
import sys

CPU_BACKENDS = {"", "pf_track", "cpu-omp"}
KEY = ("particles", "steps", "radars", "ensemble", "impact_every", "seed")


def tol_ok(name, test, ref, spread_ref):
    """Return (ok, allowed) for one metric."""
    if name == "rmse_pos_m":
        allowed = 0.03 * ref                    # 3 %
    elif name == "impact_spread_m":
        allowed = 0.10 * ref                    # 10 %
    elif name == "impact_err_m":
        allowed = max(30.0, 0.15 * spread_ref)  # 15 % of the footprint spread
    elif name == "n_resample":
        allowed = max(3.0, 0.10 * ref)
    else:
        raise KeyError(name)
    return abs(test - ref) <= allowed, allowed


def main(paths, gate=None):
    rows = []
    for p in paths:
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    ref, tst = {}, []
    for r in rows:
        k = tuple(r[c] for c in KEY)
        if (r.get("backend") or "") in CPU_BACKENDS:
            ref.setdefault(k, []).append(r)
        else:
            tst.append(r)
    if not tst:
        print("check_gpu: no GPU rows found")
        return 1

    metrics = ("rmse_pos_m", "impact_err_m", "impact_spread_m", "n_resample")
    fails = 0
    print("| backend | precision | N | seed | metric | CPU mean (n) [min, max] | GPU | dist. to band "
          "| allowed | |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in tst:
        k = tuple(r[c] for c in KEY)
        refs = ref.get(k)
        if not refs:
            print(f"| {r['backend']} | {r.get('precision', '')} | {r['particles']} | {r['seed']} "
                  f"| (no CPU reference row) | | | | | FAIL |")
            fails += 1
            continue
        mean = {m: sum(float(x[m]) for x in refs) / len(refs) for m in metrics}
        lo = {m: min(float(x[m]) for x in refs) for m in metrics}
        hi = {m: max(float(x[m]) for x in refs) for m in metrics}
        gated = gate is None or r.get("precision") == gate
        for m in metrics:
            t = float(r[m])
            dist = max(lo[m] - t, t - hi[m], 0.0)          # 0 inside the CPU band
            _, allowed = tol_ok(m, t, mean[m], mean["impact_spread_m"])
            ok = dist <= allowed
            verdict = "ok" if ok else ("FAIL" if gated else "out (not gated)")
            fails += (not ok) and gated
            print(f"| {r['backend']} | {r.get('precision', '')} | {r['particles']} | {r['seed']} | {m} "
                  f"| {mean[m]:.2f} ({len(refs)}) [{lo[m]:.2f}, {hi[m]:.2f}] | {t:.2f} | {dist:.2f} "
                  f"| {allowed:.2f} | {verdict} |")
    print()
    print("END-TO-END CHECK:", "PASS" if fails == 0 else f"FAIL ({fails} metric(s) out of tolerance)")
    return 1 if fails else 0


if __name__ == "__main__":
    args, gate = sys.argv[1:], None
    if len(args) >= 2 and args[0] == "--gate":
        gate, args = args[1], args[2:]
    if not args:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(args, gate))
