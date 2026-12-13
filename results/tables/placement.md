# Sensor placement: placement_sweep_44747.csv + placement_refine_45283.csv

7692 tracker runs over 487 layouts (grid 420, random_ctrl 32, random_sbest 32, ref 3).
RMSE = position RMSE over the 200 tracked updates (m). Δ columns are paired over common seeds (same seeds for every layout); a CI that excludes 0 is a significant difference.

## Best layouts (3 radars), position RMSE

| # | layout | group | parameters (km, deg) | seeds | RMSE mean ± 95% CI (m) | sd | Δ vs ref3 (paired) | Δ vs #1 (paired) | final err | impact err | footprint spread ± CI | CRLB RMSE | CRLB footprint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | g0013 | grid | u=-100 v=0 ρ=10 φ=0 | 100 | 14.6 ± 0.4 | 2.2 | -25.4 ± 1.1 | 0.0 | 12.1 | 110 | 267 ± 4 | 13.7 | 190 |
| 2 | g0082 | grid | u=-120 v=0 ρ=10 φ=60 | 100 | 16.1 ± 0.9 | 4.7 | -24.0 ± 1.3 | 1.4 ± 0.7 | 15.4 | 122 | 293 ± 5 | 14.6 | 201 |
| 3 | g0003 | grid | u=-100 v=0 ρ=5 φ=0 | 100 | 16.4 ± 0.7 | 3.7 | -23.6 ± 1.1 | 1.8 ± 0.4 | 12.1 | 107 | 264 ± 4 | 15.7 | 191 |
| 4 | r01950 | random_sbest | centroid u=-106 v=7, mean radius 24 | 100 | 16.8 ± 0.7 | 3.7 | -23.3 ± 1.2 | 2.1 ± 0.5 | 13.3 | 120 | 291 ± 4 | 15.3 | 199 |
| 5 | r03969 | random_sbest | centroid u=-103 v=18, mean radius 19 | 100 | 17.1 ± 1.5 | 7.4 | -23.0 ± 1.8 | 2.5 ± 1.3 | 12.3 | 119 | 285 ± 4 | 15.3 | 197 |
| 6 | r03146 | random_sbest | centroid u=-107 v=-23, mean radius 28 | 12 | 17.3 ± 1.7 | 2.6 | -23.8 ± 4.3 | 2.6 ± 1.7 | 11.6 | 95 | 305 ± 24 | 16.4 | 197 |
| 7 | r02047 | random_sbest | centroid u=-67 v=22, mean radius 69 | 100 | 17.3 ± 0.4 | 1.9 | -22.8 ± 1.1 | 2.6 ± 0.4 | 12.9 | 138 | 312 ± 5 | 15.9 | 206 |
| 8 | r03607 | random_sbest | centroid u=-109 v=21, mean radius 22 | 100 | 17.3 ± 0.6 | 2.8 | -22.8 ± 1.1 | 2.6 ± 0.5 | 14.0 | 129 | 301 ± 5 | 15.8 | 199 |
| 9 | r01339 | random_sbest | centroid u=-68 v=-1, mean radius 64 | 12 | 17.3 ± 1.5 | 2.4 | -23.7 ± 3.4 | 2.6 ± 1.2 | 9.7 | 84 | 322 ± 14 | 16.3 | 207 |
| 10 | r00853 | random_sbest | centroid u=-69 v=-20, mean radius 53 | 12 | 17.3 ± 1.9 | 3.1 | -23.7 ± 3.4 | 2.6 ± 1.1 | 13.8 | 118 | 292 ± 18 | 15.5 | 204 |
| ref | ref12 | ref | default 12-radar 40 km ring | 12 | 22.1 ± 2.9 | 4.5 | -18.9 ± 4.3 | 7.4 ± 2.9 | 9.7 | 192 | 387 ± 39 | 20.4 | 211 |
| ref | ref3 | ref | default 3-radar 40 km ring | 100 | 40.1 ± 1.2 | 6.0 | 0.0 ± 0.0 | 25.4 ± 1.1 | 20.7 | 288 | 651 ± 16 | 37.9 | 265 |
| ref | ref6 | ref | default 6-radar 40 km ring | 12 | 28.8 ± 1.4 | 2.3 | -12.2 ± 3.7 | 14.1 ± 2.0 | 15.7 | 313 | 486 ± 27 | 27.7 | 234 |

## Best layouts with every radar within 60 km of the defended point

(the unconstrained optimum puts the radars under the observed part of the flight, 70-120 km uprange; this is the answer when the radars must stay on home ground)

| # | layout | parameters | seeds | RMSE ± CI | Δ vs ref3 | footprint spread | CRLB |
|---|---|---|---|---|---|---|---|
| 1 | g0117 | u=-20 v=0 ρ=40 φ=60 | 12 | 33.4 ± 2.7 | -7.6 ± 1.8 | 498 | 31.2 |
| 2 | g0026 | u=-40 v=0 ρ=20 φ=0 | 12 | 33.8 ± 2.9 | -7.2 ± 1.5 | 450 | 32.0 |
| 3 | g0047 | u=-20 v=0 ρ=40 φ=0 | 12 | 35.3 ± 3.4 | -5.7 ± 0.9 | 533 | 33.4 |
| 4 | g0086 | u=-40 v=0 ρ=10 φ=60 | 12 | 35.5 ± 2.9 | -5.5 ± 3.1 | 491 | 33.4 |
| 5 | g0016 | u=-40 v=0 ρ=10 φ=0 | 12 | 35.7 ± 2.8 | -5.4 ± 2.4 | 494 | 33.4 |

## Secondary objective: impact-footprint spread (m)

| # | layout | parameters | seeds | spread ± CI | impact err | RMSE |
|---|---|---|---|---|---|---|
| 1 | g0073 | u=-100 v=0 ρ=5 φ=60 | 100 | 261 ± 4 | 107 | 17.6 |
| 2 | g0003 | u=-100 v=0 ρ=5 φ=0 | 100 | 264 ± 4 | 107 | 16.4 |
| 3 | g0083 | u=-100 v=0 ρ=10 φ=60 | 100 | 265 ± 4 | 128 | 17.6 |
| 4 | g0013 | u=-100 v=0 ρ=10 φ=0 | 100 | 267 ± 4 | 110 | 14.6 |
| 5 | r01847 | centroid u=-101 v=11, mean radius 15 | 100 | 283 ± 5 | 145 | 18.8 |

## Surrogate (Cramér-Rao bound) vs particle filter

487 layouts. Rank agreement with the PF mean (1 = same order):

| surrogate | vs PF | Spearman ρ | Kendall τ | PF / bound (median, range) |
|---|---|---|---|---|
| CRLB position RMSE | RMSE | 0.993 | 0.948 | 1.08 (1.01-2.01) |
| static GDOP, mid-track | RMSE | 0.981 | 0.895 | - |
| CRLB footprint | footprint spread | 0.964 | 0.860 | 2.00 (1.37-3.71) |

Pruning: if only the surrogate's best q% of these layouts had been run with the PF, how many of the PF's 10 best would have been kept?

| q | layouts run | PF top-10 kept | PF best kept |
|---|---|---|---|
| 5% | 24 | 7/10 | yes |
| 10% | 49 | 10/10 | yes |
| 20% | 97 | 10/10 | yes |
| 30% | 146 | 10/10 | yes |
| 50% | 244 | 10/10 | yes |

The surrogate's best 38 of 487 (8%) contain all of the PF top 10.

## Random candidates: surrogate-pruned vs chance

4000 random 3-radar layouts, bound computed for all (median 25.6 m, best 14.0 m).

| group | layouts | PF RMSE median | best | worst |
|---|---|---|---|---|
| random_sbest | 32 | 17.6 | 16.8 | 24.5 |
| random_ctrl | 32 | 25.3 | 20.1 | 49.0 |
| grid (for comparison) | 420 | 32.4 | 14.6 | 66.8 |

## Does the ranking hold at 1e6 particles? (seeds 1-12)

| layout | RMSE 1e5 (same seeds) | RMSE 1e6 | spread 1e5 | spread 1e6 | rank 1e5 | rank 1e6 |
|---|---|---|---|---|---|---|
| r02827 | 15.9 ± 1.8 | 14.8 ± 1.8 | 292 | 242 | 4 | 3 |
| ref3 | 41.0 ± 3.9 | 38.6 ± 4.1 | 645 | 400 | 5 | 5 |
| r03607 | 15.8 ± 1.0 | 14.7 ± 0.9 | 299 | 238 | 2 | 2 |
| g0083 | 15.8 ± 1.3 | 15.2 ± 1.3 | 266 | 220 | 3 | 4 |
| g0013 | 14.7 ± 1.6 | 14.1 ± 1.5 | 267 | 218 | 1 | 1 |

## Task-farm throughput (runs of 1e5 particles, 200 updates)

Efficiency = runs/hour / (cores x runs/hour of 1 core, 1 thread = 434). Busy = time inside tracker runs / (workers x makespan): 1 - busy is farm overhead + tail. Medians over repeats.

| nodes | threads/run | cores | ranks | runs | makespan (s) | runs/hour | runs/h/core | efficiency | busy | core-s/run |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 4 | 33.2 | 434 | 434 | 100% | 100% | 8.29 |
| 1 | 1 | 2 | 2 | 8 | 32.1 | 898 | 449 | 103% | 95% | 8.02 |
| 1 | 1 | 4 | 4 | 16 | 31.4 | 1836 | 459 | 106% | 90% | 7.85 |
| 1 | 1 | 8 | 8 | 32 | 31.3 | 3684 | 461 | 106% | 88% | 7.82 |
| 1 | 1 | 16 | 16 | 64 | 31.6 | 7293 | 456 | 105% | 87% | 7.90 |
| 1 | 1 | 32 | 32 | 128 | 32.3 | 14253 | 445 | 103% | 87% | 8.08 |
| 1 | 2 | 2 | 1 | 8 | 30.8 | 935 | 467 | 108% | 100% | 7.70 |
| 1 | 2 | 4 | 2 | 16 | 30.1 | 1915 | 479 | 110% | 97% | 7.52 |
| 1 | 2 | 8 | 4 | 32 | 29.9 | 3850 | 481 | 111% | 95% | 7.48 |
| 1 | 2 | 16 | 8 | 64 | 29.9 | 7705 | 482 | 111% | 94% | 7.48 |
| 1 | 2 | 32 | 16 | 128 | 30.4 | 15148 | 473 | 109% | 93% | 7.61 |
| 1 | 4 | 4 | 1 | 16 | 28.7 | 2011 | 503 | 116% | 100% | 7.17 |
| 1 | 4 | 8 | 2 | 32 | 29.0 | 3968 | 496 | 114% | 98% | 7.26 |
| 1 | 4 | 16 | 4 | 64 | 28.3 | 8140 | 509 | 117% | 97% | 7.08 |
| 1 | 4 | 32 | 8 | 128 | 29.3 | 15708 | 491 | 113% | 97% | 7.33 |
| 1 | 8 | 8 | 1 | 32 | 28.9 | 3981 | 498 | 115% | 100% | 7.24 |
| 1 | 8 | 16 | 2 | 64 | 28.8 | 8008 | 501 | 115% | 99% | 7.19 |
| 1 | 8 | 32 | 4 | 128 | 29.2 | 15798 | 494 | 114% | 99% | 7.29 |
| 2 | 1 | 2 | 2 | 8 | 30.9 | 933 | 466 | 107% | 96% | 7.72 |
| 2 | 1 | 4 | 4 | 16 | 31.2 | 1847 | 462 | 106% | 90% | 7.80 |
| 2 | 1 | 8 | 8 | 32 | 30.8 | 3738 | 467 | 108% | 89% | 7.71 |
| 2 | 1 | 16 | 16 | 64 | 30.9 | 7463 | 466 | 107% | 88% | 7.72 |
| 2 | 1 | 32 | 32 | 128 | 30.6 | 15055 | 470 | 108% | 89% | 7.65 |
| 2 | 4 | 8 | 2 | 32 | 28.0 | 4119 | 515 | 119% | 99% | 6.99 |
| 2 | 4 | 16 | 4 | 64 | 28.0 | 8221 | 514 | 118% | 98% | 7.01 |
| 2 | 4 | 32 | 8 | 128 | 28.4 | 16245 | 508 | 117% | 97% | 7.09 |

N = 1e6 cost probe (full node, 2 runs per worker):

| threads/run | cores | runs | runs/hour | core-s/run | mean run (s) |
|---|---|---|---|---|---|
| 1 | 32 | 64 | 1540 | 74.8 | 52.8 |
| 4 | 32 | 16 | 1535 | 75.1 | 14.1 |

## Core-hours for the EuroHPC plan

Measured, production sweep: 5844 runs, 15941 runs/hour on 32 cores, busy 100%, **7.23 core-s per run** (1e5 particles, farm overhead included).
Measured, N = 1e6: **74.8 core-s per run** (full node, best threads/run).

Radar count scales the cost by ≈ 1 + 0.062 (R - 3) (weight stage, job 34211: 6 radars 1.19x, 12 radars 1.55x). Farm efficiency at scale: 89% (lowest busy fraction measured on 2 nodes at full width). The master is one thread handling one ~0.3 kB message per run; with runs of seconds that is ~10^3 messages/s at 10^4 ranks (estimate, see REPRODUCE.md). Surrogate: ~0.2 ms per layout, negligible.

| scenario | layouts | seeds | trajectories | radars | particles | runs | core-hours | node-hours (128-core nodes) |
|---|---|---|---|---|---|---|---|---|
| this study (sweep + refine, measured rate) | - | - | 1 | 3 | 1e5 | 7,692 | 17 | 0.14 |
| same grid, 100 seeds, 1e6 | 487 | 100 | 1 | 3 | 1e6 | 48,700 | 1,141 | 8.91 |
| realistic: R = 3..8, 2000 pruned layouts per R, 50 seeds, 20 threat trajectories, 1e6 | 12000 | 50 | 20 | 3-8 | 1e6 | 12,000,000 | 324,667 | 2,536 |
| same at 1e5 particles (if the 1e5 ranking holds, cf. 1e6 table) | 12000 | 50 | 20 | 3-8 | 1e5 | 12,000,000 | 31,374 | 245 |
