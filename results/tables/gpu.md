CPU reference: results/opt_resample_37988.csv, results/cpu_breakeven_43620.csv (32 threads, parallel resample), N = 1e+04, 3e+04, 1e+05, 3e+05, 1e+06, 3e+06, 1e+07

| series | N | runs | total (s) | CPU 32 (s) | speedup | predict / weight / resample / impact (s) | copies (s) | transfer share dev / wall | host (s) | in deadline | p99 / max (ms) | RMSE (m) | setup (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUDA · RTX 6000 Ada, FP32, resident | 1e+04 | 3 | 0.014 | 0.085 | 5.85x | 0.001 / 0.003 / 0.002 / 0.005 | 0.0015 | 11.5% / 10.1% | 0.002 | 100% | 0.3 / 0.3 | 44.20 | 0.13 |
| CUDA · RTX 6000 Ada, FP32, resident | 3e+04 | 3 | 0.014 | 0.113 | 7.98x | 0.001 / 0.003 / 0.002 / 0.005 | 0.0014 | 11.0% / 9.6% | 0.002 | 100% | 0.3 / 0.3 | 42.25 | 0.12 |
| CUDA · RTX 6000 Ada, FP32, resident | 1e+05 | 3 | 0.016 | 0.230 | 14.54x | 0.001 / 0.004 / 0.002 / 0.005 | 0.0018 | 13.1% / 11.5% | 0.002 | 100% | 0.3 / 0.3 | 39.60 | 0.13 |
| CUDA · RTX 6000 Ada, FP32, resident | 3e+05 | 3 | 0.020 | 0.496 | 24.40x | 0.002 / 0.007 / 0.003 / 0.005 | 0.0013 | 6.8% / 6.2% | 0.002 | 100% | 0.4 / 0.4 | 38.84 | 0.12 |
| CUDA · RTX 6000 Ada, FP32, resident | 1e+06 | 3 | 0.034 | 1.624 | 48.38x | 0.004 / 0.014 / 0.007 / 0.005 | 0.0016 | 5.1% / 4.8% | 0.002 | 100% | 0.4 / 0.5 | 38.15 | 0.12 |
| CUDA · RTX 6000 Ada, FP32, resident | 3e+06 | 3 | 0.089 | 4.321 | 48.56x | 0.018 / 0.044 / 0.018 / 0.006 | 0.0014 | 1.6% / 1.5% | 0.002 | 100% | 0.9 / 1.1 | 37.43 | 0.13 |
| CUDA · RTX 6000 Ada, FP32, resident | 1e+07 | 3 | 0.433 | 16.125 | 37.21x | 0.111 / 0.245 / 0.066 / 0.008 | 0.0013 | 0.3% / 0.3% | 0.002 | 100% | 3.7 / 4.0 | 37.36 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 1e+04 | 3 | 0.071 | 0.085 | 1.19x | 0.005 / 0.007 / 0.003 / 0.052 | 0.0012 | 1.7% / 1.6% | 0.002 | 100% | 3.1 / 3.1 | 44.19 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 3e+04 | 3 | 0.071 | 0.113 | 1.60x | 0.006 / 0.007 / 0.003 / 0.052 | 0.0009 | 1.3% / 1.3% | 0.002 | 100% | 3.0 / 3.1 | 41.66 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 1e+05 | 3 | 0.091 | 0.230 | 2.54x | 0.015 / 0.016 / 0.005 / 0.051 | 0.0010 | 1.1% / 1.1% | 0.002 | 100% | 3.2 / 3.3 | 39.64 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 3e+05 | 3 | 0.153 | 0.496 | 3.25x | 0.043 / 0.044 / 0.012 / 0.051 | 0.0012 | 0.8% / 0.8% | 0.002 | 100% | 3.4 / 3.5 | 38.46 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 1e+06 | 3 | 0.354 | 1.624 | 4.59x | 0.131 / 0.136 / 0.033 / 0.051 | 0.0013 | 0.4% / 0.4% | 0.002 | 100% | 4.3 / 4.5 | 37.96 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 3e+06 | 3 | 0.973 | 4.321 | 4.44x | 0.386 / 0.443 / 0.088 / 0.051 | 0.0013 | 0.1% / 0.1% | 0.004 | 100% | 8.1 / 8.9 | 37.47 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, resident | 1e+07 | 3 | 3.051 | 16.125 | 5.29x | 1.278 / 1.451 / 0.261 / 0.053 | 0.0013 | 0.0% / 0.0% | 0.008 | 100% | 20.9 / 26.6 | 37.36 | 0.15 |
| CUDA · RTX 6000 Ada, FP64, copy every update | 1e+05 | 3 | 0.179 | 0.230 | 1.29x | 0.015 / 0.016 / 0.005 / 0.051 | 0.0876 | 49.8% / 49.0% | 0.003 | 100% | 3.6 / 3.7 | 39.64 | 0.13 |
| CUDA · RTX 6000 Ada, FP64, copy every update | 1e+06 | 3 | 1.203 | 1.624 | 1.35x | 0.131 / 0.136 / 0.033 / 0.051 | 0.8488 | 70.8% / 70.5% | 0.004 | 100% | 8.6 / 8.7 | 37.96 | 0.15 |
| CUDA · RTX 6000 Ada, FP64, copy every update | 1e+07 | 3 | 11.501 | 16.125 | 1.40x | 1.279 / 1.453 / 0.261 / 0.053 | 8.4467 | 73.5% / 73.4% | 0.009 | 100% | 63.1 / 63.1 | 37.36 | 0.31 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 1e+04 | 3 | 0.018 | 0.085 | 4.63x | 0.001 / 0.005 / 0.003 / 0.006 | 0.0006 | 4.0% / 3.5% | 0.002 | 100% | 0.4 / 0.4 | 44.20 | 0.14 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 3e+04 | 3 | 0.018 | 0.113 | 6.24x | 0.001 / 0.005 / 0.003 / 0.006 | 0.0007 | 4.3% / 3.8% | 0.002 | 100% | 0.4 / 0.4 | 42.25 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 1e+05 | 3 | 0.020 | 0.230 | 11.70x | 0.001 / 0.006 / 0.003 / 0.006 | 0.0012 | 6.7% / 6.0% | 0.002 | 100% | 0.4 / 0.4 | 39.60 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 3e+05 | 3 | 0.023 | 0.496 | 21.60x | 0.002 / 0.009 / 0.004 / 0.006 | 0.0007 | 3.3% / 3.0% | 0.002 | 100% | 0.4 / 0.5 | 38.84 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 1e+06 | 3 | 0.034 | 1.624 | 47.70x | 0.004 / 0.015 / 0.007 / 0.006 | 0.0006 | 1.9% / 1.8% | 0.002 | 100% | 0.5 / 0.5 | 38.15 | 0.14 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 3e+06 | 3 | 0.067 | 4.321 | 64.72x | 0.010 / 0.033 / 0.014 / 0.006 | 0.0007 | 1.0% / 1.0% | 0.002 | 100% | 0.6 / 0.9 | 37.43 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident | 1e+07 | 3 | 0.268 | 16.125 | 60.20x | 0.058 / 0.152 / 0.046 / 0.007 | 0.0010 | 0.4% / 0.4% | 0.003 | 100% | 2.5 / 2.7 | 37.36 | 0.14 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 1e+04 | 3 | 0.120 | 0.085 | 0.70x | 0.006 / 0.009 / 0.005 / 0.097 | 0.0007 | 0.6% / 0.5% | 0.002 | 100% | 5.7 / 5.8 | 44.19 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 3e+04 | 3 | 0.119 | 0.113 | 0.95x | 0.006 / 0.010 / 0.004 / 0.096 | 0.0008 | 0.7% / 0.6% | 0.002 | 100% | 5.6 / 5.7 | 41.66 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 1e+05 | 3 | 0.143 | 0.230 | 1.61x | 0.017 / 0.020 / 0.006 / 0.095 | 0.0007 | 0.5% / 0.5% | 0.002 | 100% | 5.7 / 5.9 | 39.64 | 0.16 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 3e+05 | 3 | 0.192 | 0.496 | 2.59x | 0.039 / 0.042 / 0.012 / 0.095 | 0.0010 | 0.5% / 0.5% | 0.002 | 100% | 5.9 / 6.1 | 38.46 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 1e+06 | 3 | 0.367 | 1.624 | 4.42x | 0.116 / 0.123 / 0.030 / 0.094 | 0.0010 | 0.3% / 0.3% | 0.003 | 100% | 6.6 / 7.0 | 37.96 | 0.16 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 3e+06 | 3 | 0.894 | 4.321 | 4.83x | 0.346 / 0.372 / 0.076 / 0.094 | 0.0010 | 0.1% / 0.1% | 0.004 | 100% | 9.3 / 10.2 | 37.47 | 0.16 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident | 1e+07 | 3 | 2.698 | 16.125 | 5.98x | 1.141 / 1.227 / 0.225 / 0.096 | 0.0011 | 0.0% / 0.0% | 0.008 | 100% | 18.2 / 23.2 | 37.34 | 0.17 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, copy every update | 1e+05 | 3 | 0.185 | 0.230 | 1.25x | 0.018 / 0.020 / 0.006 / 0.095 | 0.0413 | 22.7% / 22.4% | 0.003 | 100% | 5.9 / 6.1 | 39.64 | 0.15 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, copy every update | 1e+06 | 3 | 0.763 | 1.624 | 2.13x | 0.117 / 0.124 / 0.030 / 0.094 | 0.3941 | 51.9% / 51.7% | 0.004 | 100% | 8.6 / 9.0 | 37.96 | 0.17 |
| CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, copy every update | 1e+07 | 3 | 6.613 | 16.125 | 2.44x | 1.145 / 1.226 / 0.226 / 0.096 | 3.9098 | 59.2% / 59.1% | 0.009 | 100% | 37.8 / 37.9 | 37.36 | 0.32 |

(* CPU time interpolated log-log between measured N; '-' = outside the CPU range)

Break-even vs CPU 32 cores:
  CUDA · RTX 6000 Ada, FP32, resident: GPU faster over the whole compared range N = 1e+04..1e+07 (break-even below)
  CUDA · RTX 6000 Ada, FP64, resident: GPU faster over the whole compared range N = 1e+04..1e+07 (break-even below)
  CUDA · RTX 6000 Ada, FP64, copy every update: GPU faster over the whole compared range N = 1e+05..1e+07 (break-even below)
  CUDA · RTX PRO 6000 Blackwell Server Edi…, FP32, resident: GPU faster over the whole compared range N = 1e+04..1e+07 (break-even below)
  CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, resident: break-even at N ~ 3.36e+04 (log-log interpolation)
  CUDA · RTX PRO 6000 Blackwell Server Edi…, FP64, copy every update: GPU faster over the whole compared range N = 1e+05..1e+07 (break-even below)

FP32 vs FP64 (same device, resident):
| model · device | N | time FP64 / FP32 (s) | FP32 gain | RMSE FP64 / FP32 (m) | impact err FP64 / FP32 (m) | spread FP64 / FP32 (m) |
|---|---|---|---|---|---|---|
| CUDA · RTX 6000 Ada | 1e+04 | 0.071 / 0.014 | 4.92x | 44.19 / 44.20 | 21.0 / 35.8 | 1256.7 / 1164.6 |
| CUDA · RTX 6000 Ada | 3e+04 | 0.071 / 0.014 | 4.97x | 41.66 / 42.25 | 109.2 / 56.6 | 981.7 / 919.9 |
| CUDA · RTX 6000 Ada | 1e+05 | 0.091 / 0.016 | 5.73x | 39.64 / 39.60 | 52.0 / 86.2 | 574.9 / 582.5 |
| CUDA · RTX 6000 Ada | 3e+05 | 0.153 / 0.020 | 7.51x | 38.46 / 38.84 | 68.0 / 61.0 | 513.8 / 470.4 |
| CUDA · RTX 6000 Ada | 1e+06 | 0.354 / 0.034 | 10.54x | 37.96 / 38.15 | 83.3 / 71.9 | 425.1 / 428.2 |
| CUDA · RTX 6000 Ada | 3e+06 | 0.973 / 0.089 | 10.94x | 37.47 / 37.43 | 91.5 / 90.7 | 369.4 / 358.6 |
| CUDA · RTX 6000 Ada | 1e+07 | 3.051 / 0.433 | 7.04x | 37.36 / 37.36 | 121.7 / 111.5 | 320.6 / 321.5 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 1e+04 | 0.120 / 0.018 | 6.59x | 44.19 / 44.20 | 21.0 / 35.8 | 1256.7 / 1164.6 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 3e+04 | 0.119 / 0.018 | 6.56x | 41.66 / 42.25 | 109.2 / 56.6 | 981.7 / 919.9 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 1e+05 | 0.143 / 0.020 | 7.24x | 39.64 / 39.60 | 52.0 / 86.2 | 574.9 / 582.5 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 3e+05 | 0.192 / 0.023 | 8.34x | 38.46 / 38.84 | 68.0 / 61.0 | 513.8 / 470.4 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 1e+06 | 0.367 / 0.034 | 10.79x | 37.96 / 38.15 | 83.3 / 71.9 | 425.1 / 428.2 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 3e+06 | 0.894 / 0.067 | 13.39x | 37.47 / 37.43 | 91.5 / 90.7 | 369.4 / 358.6 |
| CUDA · RTX PRO 6000 Blackwell Server Edi… | 1e+07 | 2.698 / 0.268 | 10.07x | 37.34 / 37.36 | 121.5 / 123.8 | 319.8 / 321.2 |

Programming models (FP64; time = median t_total for 200 updates; transfer share = explicit copies / t_total):
| model | device | code lines | diff vs CPU back end | model-specific lines | time 1e6 / 1e7 (s) | speedup vs CPU 32, 1e6 / 1e7 | transfer share resident / step | D2H per update, resident |
|---|---|---|---|---|---|---|---|---|
| CPU OpenMP | 32 cores | 253 | (reference) | 13 #pragma omp lines | 1.624 / 16.125 | 1 / 1 | - | - |
| CUDA | RTX 6000 Ada | 450 | +431 / -234 | 87 kernel / launch / CUDA API lines | 0.354 / 3.051 | 4.6x / 5.3x | 0.04% / 71% (N=1e6) | 50 B |
| CUDA | RTX PRO 6000 Blackwell Server Edi… | 450 | +431 / -234 | 87 kernel / launch / CUDA API lines | 0.367 / 2.698 | 4.4x / 6.0x | 0.04% / 52% (N=1e6) | 50 B |

(code lines: non-blank, non-comment lines of the back-end file(s) in src/; diff = lines added / removed vs pf_backend_cpu.h (difflib). Resident transfer share at the largest N. OpenACC: the reduction results (the D2H column) are inside its stage times, so its resident share is 0 by construction; CUDA times those copies separately.)

wrote results/gpu_44726_44727_time.png, results/gpu_44726_44727_transfer.png, results/gpu_44726_44727_stages.png, results/gpu_44726_44727_deadline.png, results/gpu_44726_44727_models.png
