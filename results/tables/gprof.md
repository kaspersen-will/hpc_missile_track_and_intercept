# gprof profile of the serial build (gprof_43650)

Serial build (no `-fopenmp`), 1 core, `--steps 200 --ensemble 2000 --seed 12345`. Stage times are pf_track's own timers from the same run.

## Overhead and coverage

| N | build | t_total (s) | vs plain | predict / weight / resample / impact (s) | gprof sampled (s) | sampled / t_total |
|---|---|---|---|---|---|---|
| 1e5 | plain | 6.93 | 1.00x | 2.51 / 1.59 / 0.89 / 1.93 | - | - |
| 1e5 | pg_O3 | 6.95 | 1.00x | 2.50 / 1.59 / 0.92 / 1.93 | 6.93 | 100% |
| 1e5 | pg_noinline | 13.42 | 1.94x | 5.96 / 2.52 / 1.89 / 3.01 | 6.84 | 51% |
| 1e6 | plain | 50.82 | 1.00x | 24.93 / 15.78 / 7.96 / 1.98 | - | - |
| 1e6 | pg_O3 | 51.98 | 1.02x | 25.25 / 16.14 / 8.40 / 2.01 | 51.61 | 99% |
| 1e6 | pg_noinline | 105.74 | 2.08x | 59.77 / 25.42 / 17.13 / 3.05 | 46.41 | 44% |

`sampled / t_total` below 100% means samples were lost: gprof's histogram only covers the executable's own code, so time in shared libraries (all of libm if the `-static` link failed, see the job log) and in the kernel (page faults, the clock_gettime vDSO) is not counted. t_total excludes setup (truth, measurements), which gprof does sample, so >100% is possible at small N.

## Flat profile: pg_O3, N = 1e5 (as measured (-O3, small functions inlined into main))

Sample period 0.01 s, 6.93 s sampled.

| # | function | % time | self (s) | calls | belongs to |
|---|---|---|---|---|---|
| 1 | `main` | 26.7 | 1.84 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| 2 | `propagate_to_ground` | 22.5 | 1.55 | 40001 | impact ensemble |
| 3 | `__ieee754_atan2_fma` | 19.1 | 1.32 | - | libm: weight (az/el angles) |
| 4 | `__cos_fma` | 13.4 | 0.93 | - | libm: Box-Muller (RNG) |
| 5 | `__ieee754_log_fma` | 5.7 | 0.39 | - | libm: deriv (air density), Box-Muller, log-weights |
| 6 | `expf64` | 5.0 | 0.35 | - | libm: deriv (air density), Box-Muller, log-weights |
| 7 | `__ieee754_exp_fma` | 4.6 | 0.32 | - | libm: deriv (air density), Box-Muller, log-weights |
| 8 | `atan2` | 1.3 | 0.09 | - | libm: weight (az/el angles) |
| 9 | `log` | 0.6 | 0.04 | - | libm: deriv (air density), Box-Muller, log-weights |
| 10 | `rng_key` | 0.3 | 0.02 | 5240052 | RNG: predict noise, roughening, init |
| 11 | `_init` | 0.3 | 0.02 | - |  |
| 12 | `__sin_fma` | 0.2 | 0.02 | - | libm: Box-Muller (RNG) |

libm functions in total: 3.48 s = 50% of sampled time.

## Flat profile: pg_O3, N = 1e6 (as measured (-O3, small functions inlined into main))

Sample period 0.01 s, 51.61 s sampled.

| # | function | % time | self (s) | calls | belongs to |
|---|---|---|---|---|---|
| 1 | `main` | 38.0 | 19.60 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| 2 | `__ieee754_atan2_fma` | 23.3 | 12.01 | - | libm: weight (az/el angles) |
| 3 | `__cos_fma` | 19.7 | 10.16 | - | libm: Box-Muller (RNG) |
| 4 | `__ieee754_log_fma` | 7.1 | 3.68 | - | libm: deriv (air density), Box-Muller, log-weights |
| 5 | `expf64` | 3.2 | 1.68 | - | libm: deriv (air density), Box-Muller, log-weights |
| 6 | `__ieee754_exp_fma` | 3.0 | 1.57 | - | libm: deriv (air density), Box-Muller, log-weights |
| 7 | `propagate_to_ground` | 3.0 | 1.54 | 40001 | impact ensemble |
| 8 | `atan2` | 1.1 | 0.58 | - | libm: weight (az/el angles) |
| 9 | `log` | 0.6 | 0.32 | - | libm: deriv (air density), Box-Muller, log-weights |
| 10 | `rng_key` | 0.3 | 0.16 | 47040047 | RNG: predict noise, roughening, init |
| 11 | `_init` | 0.2 | 0.13 | - |  |
| 12 | `__sin_fma` | 0.2 | 0.09 | - | libm: Box-Muller (RNG) |

libm functions in total: 30.16 s = 58% of sampled time.

## Flat profile: pg_noinline, N = 1e5 (-O3 -fno-inline (each function keeps its symbol))

Sample period 0.01 s, 6.84 s sampled.

| # | function | % time | self (s) | calls | belongs to |
|---|---|---|---|---|---|
| 1 | `__ieee754_atan2_fma` | 18.1 | 1.23 | - | libm: weight (az/el angles) |
| 2 | `deriv` | 17.3 | 1.18 | 184863052 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| 3 | `__cos_fma` | 12.5 | 0.85 | - | libm: Box-Muller (RNG) |
| 4 | `rk4` | 11.4 | 0.77 | 46215763 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| 5 | `__ieee754_exp_fma` | 11.3 | 0.77 | - | libm: deriv (air density), Box-Muller, log-weights |
| 6 | `expf64` | 4.7 | 0.32 | - | libm: deriv (air density), Box-Muller, log-weights |
| 7 | `__ieee754_log_fma` | 3.8 | 0.26 | - | libm: deriv (air density), Box-Muller, log-weights |
| 8 | `main` | 3.4 | 0.23 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| 9 | `__init_misc` | 3.2 | 0.22 | - |  |
| 10 | `mix64` | 2.9 | 0.20 | 258165619 | RNG: predict noise, roughening, init |
| 11 | `gauss` | 1.8 | 0.12 | 91201806 | RNG: predict noise, roughening, init |
| 12 | `measure` | 1.6 | 0.11 | 60000600 | weight (3 radars x range/az/el) |

libm functions in total: 3.55 s = 52% of sampled time.

## Flat profile: pg_noinline, N = 1e6 (-O3 -fno-inline (each function keeps its symbol))

Sample period 0.01 s, 46.41 s sampled.

| # | function | % time | self (s) | calls | belongs to |
|---|---|---|---|---|---|
| 1 | `__ieee754_atan2_fma` | 25.4 | 11.79 | - | libm: weight (az/el angles) |
| 2 | `__cos_fma` | 16.7 | 7.74 | - | libm: Box-Muller (RNG) |
| 3 | `deriv` | 11.8 | 5.48 | 904833772 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| 4 | `__ieee754_exp_fma` | 8.4 | 3.89 | - | libm: deriv (air density), Box-Muller, log-weights |
| 5 | `rk4` | 7.0 | 3.27 | 226208443 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| 6 | `main` | 4.9 | 2.26 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| 7 | `mix64` | 4.5 | 2.06 | 2505165599 | RNG: predict noise, roughening, init |
| 8 | `__ieee754_log_fma` | 3.8 | 1.76 | - | libm: deriv (air density), Box-Muller, log-weights |
| 9 | `expf64` | 3.7 | 1.72 | - | libm: deriv (air density), Box-Muller, log-weights |
| 10 | `__init_misc` | 2.8 | 1.28 | - |  |
| 11 | `measure` | 1.9 | 0.87 | 600000600 | weight (3 radars x range/az/el) |
| 12 | `u01` | 1.4 | 0.65 | 1764043658 | RNG: predict noise, roughening, init |

libm functions in total: 27.68 s = 60% of sampled time.

## Call graph (pg_noinline, N = 1e5): inclusive time = self + children

| function | self (s) | children (s) | inclusive (s) | calls | stage |
|---|---|---|---|---|---|
| `main` | 0.23 | 2.67 | 2.90 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| `propagate_to_ground` | 0.07 | 1.10 | 1.17 | 40001 | impact ensemble |
| `rk4` | 0.77 | 1.18 | 1.95 | 46215763 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| `deriv` | 1.18 | 0.00 | 1.18 | 184863052 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| `measure` | 0.11 | 0.00 | 0.11 | 60000600 | weight (3 radars x range/az/el) |
| `gauss` | 0.12 | 0.24 | 0.36 | 91201806 | RNG: predict noise, roughening, init |
| `build_cdf` | 0.00 | 0.00 | 0.00 | 68 | resample |
| `resample_systematic` | 0.07 | 0.00 | 0.07 | 51 | resample |

`rk4` by caller (gprof splits self+children in proportion to call counts):

- from `main` (predict + truth): 0.84 s, calls 20002000/46215763
- from `propagate_to_ground` (impact ensemble): 1.11 s, calls 26213763/46215763

## Call graph (pg_noinline, N = 1e6): inclusive time = self + children

| function | self (s) | children (s) | inclusive (s) | calls | stage |
|---|---|---|---|---|---|
| `main` | 2.26 | 14.22 | 16.48 | 1 | main: stage loops inlined into it (predict/weight/resample bodies, reductions) |
| `propagate_to_ground` | 0.15 | 1.01 | 1.16 | 40001 | impact ensemble |
| `rk4` | 3.27 | 5.48 | 8.75 | 226208443 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| `deriv` | 5.48 | 0.00 | 5.48 | 904833772 | physics: predict (1 RK4 step/particle) + impact (RK4 to the ground) |
| `measure` | 0.87 | 0.00 | 0.87 | 600000600 | weight (3 radars x range/az/el) |
| `gauss` | 0.64 | 2.10 | 2.74 | 882001806 | RNG: predict noise, roughening, init |
| `build_cdf` | 0.04 | 0.00 | 0.04 | 64 | resample |
| `resample_systematic` | 0.52 | 0.00 | 0.52 | 46 | resample |

`rk4` by caller (gprof splits self+children in proportion to call counts):

- from `propagate_to_ground` (impact ensemble): 1.01 s, calls 26206443/226208443
- from `main` (predict + truth): 7.74 s, calls 200002000/226208443

