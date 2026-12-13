figures: results/stonesoup_45285_accuracy.png, results/stonesoup_45285_time.png, results/stonesoup_45285_stress.png
# Stone Soup vs pf_track

C rows: 80 (results/ss_c_45285.csv); Stone Soup rows: 180 (results/ss_stonesoup_45285.csv)

Seeds: 1 2 3 4 5. Accuracy = mean over seeds (pf_track rows at every thread count are pooled: they differ only in rounding). Time = median over seeds of the filter time per update (predict + weight/update + resample, no impact ensemble). Stone Soup is one Python process, BLAS pinned to 1 thread.

## radars = 3

| filter | N | runs | ok | RMSE (m) | final err (m) | impact err (m) | impact spread (m) | final pos sd (m) | resamples | ms / update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pf_track 1t | 1000 | 5 | 5 | 57.5 | 35.3 | 1288 | 7185 | - | 121 | 0.285 |
| pf_track 1t | 10000 | 5 | 5 | 44.5 | 24.2 | 539 | 1574 | - | 77 | 2.484 |
| pf_track 1t | 100000 | 5 | 5 | 38.9 | 21.4 | 246 | 629 | - | 56 | 23.286 |
| pf_track 1t | 1000000 | 5 | 5 | 36.3 | 18.7 | 199 | 393 | - | 45 | 222.547 |
| pf_track 32t | 1000 | 5 | 5 | 57.4 | 34.3 | 1255 | 7568 | - | 122 | 0.099 |
| pf_track 32t | 10000 | 5 | 5 | 44.8 | 25.0 | 583 | 1662 | - | 78 | 0.176 |
| pf_track 32t | 100000 | 5 | 5 | 39.1 | 21.7 | 263 | 612 | - | 55 | 0.848 |
| pf_track 32t | 1000000 | 5 | 5 | 36.3 | 18.8 | 197 | 390 | - | 45 | 7.536 |
| SS pf_rough | 1000 | 5 | 5 | 58.6 | 34.3 | 1808 | 6805 | 56.8 | 124 | 1.282 |
| SS pf_rough | 10000 | 5 | 5 | 44.8 | 24.9 | 570 | 1626 | 37.6 | 78 | 3.073 |
| SS pf_rough | 100000 | 5 | 5 | 39.1 | 21.6 | 260 | 627 | 27.6 | 56 | 24.738 |
| SS pf_rough | 1000000 | 5 | 5 | 36.3 | 18.8 | 196 | 391 | 23.2 | 45 | 316.933 |
| SS pf_mcmc | 1000 | 5 | 5 | 86.1 | 92.4 | 374 | 240 | 15.9 | 38 | 1.198 |
| SS pf_mcmc | 10000 | 5 | 5 | 38.9 | 16.0 | 143 | 307 | 21.4 | 38 | 3.493 |
| SS pf_mcmc | 100000 | 5 | 5 | 35.2 | 15.5 | 127 | 313 | 21.3 | 38 | 32.935 |
| SS pf_none | 1000 | 5 | 5 | 529.9 | 846.4 | 4100 | 122 | 3.6 | 38 | 0.890 |
| SS pf_none | 10000 | 5 | 5 | 234.1 | 333.2 | 1379 | 180 | 10.5 | 39 | 2.548 |
| SS pf_none | 100000 | 5 | 5 | 47.8 | 24.7 | 169 | 242 | 18.2 | 32 | 22.626 |
| SS ekf | - | 5 | 5 | 34.5 | 13.7 | 118 | 266 | 19.6 | - | 1.065 |
| SS ukf | - | 5 | 5 | 34.5 | 13.7 | 118 | 267 | 19.6 | - | 1.750 |

Paired, same seed and N: Stone Soup pf_rough (same algorithm as pf_track) minus pf_track. `in C band` = Stone Soup value inside [min, max] of the pf_track rows for that seed (all thread counts), widened by 10% of the band's centre.

| N | seeds | mean dRMSE (m) | max abs dRMSE (m) | RMSE in C band | mean d impact spread (m) | SS ms / C 1t ms | SS ms / C max-t ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 5 | +1.2 | 4.5 | 5/5 | -572 | 4.6 | 13.3 |
| 10000 | 5 | +0.1 | 1.2 | 5/5 | +8 | 1.2 | 17.7 |
| 100000 | 5 | +0.1 | 0.4 | 5/5 | +7 | 1.1 | 29.0 |
| 1000000 | 5 | +0.0 | 0.3 | 5/5 | -0 | 1.4 | 41.9 |

## radars = 1

| filter | N | runs | ok | RMSE (m) | final err (m) | impact err (m) | impact spread (m) | final pos sd (m) | resamples | ms / update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pf_track 1t | 1000 | 5 | 5 | 155.6 | 113.4 | 9920 | 22700 | - | 121 | 0.242 |
| pf_track 1t | 10000 | 5 | 5 | 107.8 | 91.8 | 1667 | 4796 | - | 67 | 1.945 |
| pf_track 1t | 100000 | 5 | 5 | 90.7 | 78.4 | 951 | 1546 | - | 47 | 18.238 |
| pf_track 1t | 1000000 | 5 | 5 | 83.7 | 66.5 | 667 | 896 | - | 38 | 174.339 |
| pf_track 32t | 1000 | 5 | 5 | 155.8 | 116.4 | 7913 | 23202 | - | 121 | 0.102 |
| pf_track 32t | 10000 | 5 | 5 | 106.9 | 97.7 | 1623 | 4966 | - | 66 | 0.153 |
| pf_track 32t | 100000 | 5 | 5 | 90.4 | 78.5 | 963 | 1522 | - | 46 | 0.664 |
| pf_track 32t | 1000000 | 5 | 5 | 83.7 | 65.4 | 625 | 864 | - | 38 | 5.802 |
| SS pf_rough | 1000 | 5 | 5 | 157.4 | 109.2 | 9528 | 30002 | 201.2 | 122 | 1.019 |
| SS pf_rough | 10000 | 5 | 5 | 113.2 | 94.1 | 1838 | 5209 | 114.8 | 72 | 2.070 |
| SS pf_rough | 100000 | 5 | 5 | 89.4 | 77.7 | 963 | 1534 | 78.6 | 45 | 16.803 |
| SS pf_rough | 1000000 | 5 | 5 | 83.5 | 67.0 | 669 | 889 | 65.1 | 38 | 212.374 |
| SS pf_mcmc | 1000 | 5 | 5 | 94.7 | 68.2 | 571 | 379 | 42.5 | 29 | 0.718 |
| SS pf_mcmc | 10000 | 5 | 5 | 81.2 | 48.7 | 398 | 529 | 55.5 | 33 | 2.199 |
| SS pf_mcmc | 100000 | 5 | 5 | 80.2 | 51.6 | 381 | 538 | 55.9 | 32 | 21.960 |
| SS pf_none | 1000 | 5 | 5 | 553.7 | 921.4 | 4083 | 202 | 13.0 | 25 | 0.571 |
| SS pf_none | 10000 | 5 | 5 | 225.2 | 330.9 | 1333 | 284 | 25.9 | 28 | 1.518 |
| SS pf_none | 100000 | 5 | 5 | 101.9 | 94.8 | 643 | 382 | 42.6 | 28 | 15.630 |
| SS ekf | - | 5 | 5 | 78.2 | 47.9 | 363 | 453 | 51.5 | - | 0.551 |
| SS ukf | - | 5 | 5 | 78.3 | 47.8 | 361 | 453 | 51.5 | - | 0.825 |

Paired, same seed and N: Stone Soup pf_rough (same algorithm as pf_track) minus pf_track. `in C band` = Stone Soup value inside [min, max] of the pf_track rows for that seed (all thread counts), widened by 10% of the band's centre.

| N | seeds | mean dRMSE (m) | max abs dRMSE (m) | RMSE in C band | mean d impact spread (m) | SS ms / C 1t ms | SS ms / C max-t ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 5 | +1.7 | 9.3 | 5/5 | +7051 | 4.2 | 10.1 |
| 10000 | 5 | +5.8 | 16.3 | 4/5 | +327 | 1.1 | 13.5 |
| 100000 | 5 | -1.1 | 1.8 | 5/5 | -0 | 0.9 | 24.5 |
| 1000000 | 5 | -0.2 | 0.4 | 5/5 | +9 | 1.2 | 36.3 |

## Stress: prior offset and sd scaled (Stone Soup only)

| filter | N | prior scale | runs | ok (finite) | RMSE (m) median | RMSE < 100 m | impact err (m) median |
|---|---:|---:|---:|---:|---:|---:|---:|
| SS pf_rough | 100000 | 1 | 5 | 5 | 38.1 | 5/5 | 229 |
| SS pf_rough | 100000 | 5 | 5 | 5 | 45.3 | 5/5 | 248 |
| SS pf_rough | 100000 | 20 | 5 | 5 | 565.2 | 2/5 | 1423 |
| SS pf_mcmc | 100000 | 1 | 5 | 5 | 33.2 | 5/5 | 133 |
| SS pf_mcmc | 100000 | 5 | 5 | 5 | 40.7 | 5/5 | 156 |
| SS pf_mcmc | 100000 | 20 | 5 | 3 | 15483.3 | 0/5 | 96058 |
| SS ekf | - | 1 | 5 | 5 | 32.3 | 5/5 | 117 |
| SS ekf | - | 5 | 5 | 5 | 38.7 | 5/5 | 115 |
| SS ekf | - | 20 | 5 | 5 | 46.3 | 5/5 | 115 |
| SS ukf | - | 1 | 5 | 5 | 32.2 | 5/5 | 116 |
| SS ukf | - | 5 | 5 | 5 | 38.7 | 5/5 | 115 |
| SS ukf | - | 20 | 5 | 5 | 44.2 | 5/5 | 112 |

