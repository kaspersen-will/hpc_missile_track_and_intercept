figure: results/scan_bench.png
# GPU resampling scan: libraries vs hand-written

Rows: 45; correctness failures: 0.

Variants: `cub` = CUB DeviceScan + lower_bound/thread (pf_track_cuda); `cub_walk` = CUB DeviceScan + chunked walk (32 outputs/thread); `acc3` = hand: OpenACC 3-level scheme, CUDA port; `blocked` = hand: reduce-then-scan, warp shuffles; `thrust` = Thrust inclusive_scan + upper_bound.

## NVIDIA RTX PRO 6000 Blackwell Server Edition (julia)

Median over reps, ms. scan = CDF incl. cdf[N-1] = 1; total = scan + selection.

| N | cub scan | cub_walk scan | acc3 scan | blocked scan | thrust scan | cub total | cub_walk total | acc3 total | blocked total | thrust total | CPU serial (1 core) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e+04 | 0.0152 | 0.0158 | 0.0406 | 0.0162 | 0.0190 | 0.0214 | 0.0591 | 0.0467 | 0.0223 | 0.0320 | 0.15 |
| 3e+04 | 0.0161 | 0.0162 | 0.0531 | 0.0162 | 0.0188 | 0.0223 | 0.0602 | 0.0592 | 0.0223 | 0.0323 | 0.41 |
| 1e+05 | 0.0153 | 0.0152 | 0.0531 | 0.0162 | 0.0199 | 0.0239 | 0.0622 | 0.0613 | 0.0244 | 0.0353 | 1.38 |
| 3e+05 | 0.0162 | 0.0162 | 0.0562 | 0.0177 | 0.0214 | 0.0347 | 0.0633 | 0.0746 | 0.0362 | 0.0444 | 4.08 |
| 1e+06 | 0.0202 | 0.0203 | 0.0631 | 0.0223 | 0.0257 | 0.0653 | 0.0674 | 0.1082 | 0.0674 | 0.0770 | 13.44 |
| 3e+06 | 0.0326 | 0.0326 | 0.0910 | 0.0428 | 0.0390 | 0.1698 | 0.1104 | 0.2267 | 0.1800 | 0.1803 | 40.13 |
| 1e+07 | 0.1034 | 0.1027 | 0.3547 | 0.1447 | 0.1032 | 0.5768 | 0.4136 | 0.8276 | 0.6195 | 0.5763 | 134.17 |
| 3e+07 | 0.3219 | 0.3182 | 1.3531 | 0.5073 | 0.3153 | 1.7540 | 1.1928 | 2.7917 | 1.9607 | 1.7366 | 401.79 |
| 1e+08 | 1.0775 | 1.0768 | 6.0612 | 1.7295 | 1.1351 | 6.1023 | 3.5710 | 11.0941 | 6.7860 | 6.1398 | 1347.42 |

Scan bandwidth (GB/s, 16 B x N / median scan time) and time relative to CUB (scan only; >1 = slower than CUB):

| N | cub GB/s | cub_walk GB/s | acc3 GB/s | blocked GB/s | thrust GB/s | cub_walk / cub | acc3 / cub | blocked / cub | thrust / cub |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e+04 | 10 | 10 | 4 | 10 | 8 | 1.04 | 2.66 | 1.07 | 1.25 |
| 3e+04 | 30 | 30 | 9 | 30 | 26 | 1.00 | 3.29 | 1.00 | 1.17 |
| 1e+05 | 104 | 105 | 30 | 99 | 80 | 0.99 | 3.47 | 1.06 | 1.30 |
| 3e+05 | 296 | 296 | 85 | 270 | 224 | 1.00 | 3.46 | 1.09 | 1.32 |
| 1e+06 | 790 | 788 | 253 | 716 | 622 | 1.00 | 3.12 | 1.10 | 1.27 |
| 3e+06 | 1474 | 1474 | 528 | 1120 | 1232 | 1.00 | 2.79 | 1.32 | 1.20 |
| 1e+07 | 1548 | 1558 | 451 | 1105 | 1551 | 0.99 | 3.43 | 1.40 | 1.00 |
| 3e+07 | 1491 | 1508 | 355 | 946 | 1522 | 0.99 | 4.20 | 1.58 | 0.98 |
| 1e+08 | 1485 | 1486 | 264 | 925 | 1410 | 1.00 | 5.63 | 1.61 | 1.05 |

Correctness vs CPU (Kahan reference CDF + serial walk), largest N per variant:

| variant | N | cdf_err | CPU running-sum cdf_err | parent mismatches | unexplained | zero-weight picks | status |
|---|---:|---:|---:|---:|---:|---:|---|
| cub | 1e+08 | 1.9e-15 | 8.5e-12 | 2 | 0 | 0 | ok |
| cub_walk | 1e+08 | 1.7e-15 | 8.5e-12 | 2 | 0 | 0 | ok |
| acc3 | 1e+08 | 3.8e-15 | 8.5e-12 | 6 | 0 | 0 | ok |
| blocked | 1e+08 | 2.2e-16 | 8.5e-12 | 1 | 0 | 0 | ok |
| thrust | 1e+08 | 3.3e-15 | 8.5e-12 | 6 | 0 | 0 | ok |

