# Per-stage memory bandwidth vs STREAM

## STREAM Triad (GB/s, best of 10, median over jobs)

| threads | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| one NUMA domain | 48 | 58 | 58 | 59 | 58 | 89 |
| split over both domains | - | 96 | 116 | 116 | 117 | 117 |

## Byte model

| stage | bytes / particle / event | breakdown | libm calls / particle | events |
|---|---|---|---|---|
| predict | 96 | p read 48 + p write 48 (in place) | 4 exp + 4 sqrt (RK4) + 3 x (log+sqrt+cos) noise = 17 | N x steps |
| weight | 160 | loop1 p 48 + w 8 + logw 8+8WA = 72; loop2 logw 8 + w 8+8WA = 24; loop3 w 8+8 + p 48 = 64 | R x (2 sqrt + 2 atan2) + log + exp = 14 at R=3 | N x steps |
| resample | 344 | cdf: w 8+8, cdf 8+8WA = 32; walk: cdf 8 + p 48 + pnew 48+48WA = 152; w reset 8+8WA = 16; moments p 48; roughening p 48+48 = 96 | 6 x (log+sqrt+cos) roughening = 18 | N x n_resample |

Impact ensemble: 2000 samples x several hundred RK4 steps each (from ~50 km to the ground at DT 0.1 s), 48 B read per sample: compute-bound by construction, not in the table.

## Bytes moved per run (GB = bytes/particle x N x events / 1e9)

| N | steps | resamples (median) | predict GB | weight GB | resample GB |
|---|---|---|---|---|---|
| 1e6 | 200 | 46 | 96 x 1e6 x 200 = 19.2 | 160 x 1e6 x 200 = 32.0 | 344 x 1e6 x 46 = 15.8 |
| 1e6 | 200 | 45 | 96 x 1e6 x 200 = 19.2 | 160 x 1e6 x 200 = 32.0 | 344 x 1e6 x 45 = 15.5 |
| 1e7 | 200 | 36 | 96 x 1e7 x 200 = 192.0 | 160 x 1e7 x 200 = 320.0 | 344 x 1e7 x 36 = 123.8 |

## Achieved bandwidth per stage (median over repeats)

Each stage cell: stage time (s) -> GB moved / time (GB/s) -> % of STREAM Triad at the same thread count and the same number of NUMA domains. The last column is the stage time per particle and update on one core (stage time x threads / (N x events)), to compare with ~10-40 ns per libm call. threads (A/B) is the measured placement.

| run | N | threads (A/B) | STREAM GB/s | predict | weight | resample | core-ns / particle (P / W / R) | verdict (P / W / R) |
|---|---|---|---|---|---|---|---|---|
| numa_43651:sweep1 (16+16) | 1e6 | 1 (1/0) | 48 | 24.757 s -> 0.8 GB/s (2%) | 16.158 s -> 2.0 GB/s (4%) | 7.637 s -> 2.1 GB/s (4%) | 124 / 81 / 166 | compute / compute / compute |
| numa_43652:sweep1 (32+0) | 1e6 | 1 (1/0) | 48 | 24.790 s -> 0.8 GB/s (2%) | 16.161 s -> 2.0 GB/s (4%) | 7.609 s -> 2.1 GB/s (4%) | 124 / 81 / 165 | compute / compute / compute |
| numa_43651:sweep2 (16+16) | 1e6 | 2 (2/0) | 58 | 12.518 s -> 1.5 GB/s (3%) | 8.240 s -> 3.9 GB/s (7%) | 3.886 s -> 4.1 GB/s (7%) | 125 / 82 / 169 | compute / compute / compute |
| numa_43652:sweep2 (32+0) | 1e6 | 2 (2/0) | 58 | 12.434 s -> 1.5 GB/s (3%) | 8.250 s -> 3.9 GB/s (7%) | 3.819 s -> 4.1 GB/s (7%) | 124 / 83 / 166 | compute / compute / compute |
| numa_43651:sweep4 (16+16) | 1e6 | 4 (4/0) | 58 | 6.281 s -> 3.1 GB/s (5%) | 4.168 s -> 7.7 GB/s (13%) | 1.964 s -> 8.1 GB/s (14%) | 126 / 83 / 171 | compute / compute / compute |
| numa_43652:sweep4 (32+0) | 1e6 | 4 (4/0) | 58 | 6.256 s -> 3.1 GB/s (5%) | 4.136 s -> 7.7 GB/s (13%) | 1.903 s -> 8.1 GB/s (14%) | 125 / 83 / 169 | compute / compute / compute |
| numa_43651:sweep8 (16+16) | 1e6 | 8 (8/0) | 59 | 3.179 s -> 6.0 GB/s (10%) | 2.168 s -> 14.8 GB/s (25%) | 1.016 s -> 15.2 GB/s (26%) | 127 / 87 / 181 | compute / mixed / mixed |
| numa_43652:sweep8 (32+0) | 1e6 | 8 (8/0) | 59 | 3.173 s -> 6.1 GB/s (10%) | 2.164 s -> 14.8 GB/s (25%) | 1.013 s -> 15.3 GB/s (26%) | 127 / 87 / 180 | compute / mixed / mixed |
| numa_43651:close16 (16+16) | 1e6 | 16 (16/0) | 58 | 1.637 s -> 11.7 GB/s (20%) | 1.169 s -> 27.4 GB/s (47%) | 0.608 s -> 26.0 GB/s (45%) | 131 / 94 / 211 | compute / mixed / mixed |
| numa_43651:one16 (16+16) | 1e6 | 16 (16/0) | 58 | 1.636 s -> 11.7 GB/s (20%) | 1.177 s -> 27.2 GB/s (47%) | 0.616 s -> 25.7 GB/s (44%) | 131 / 94 / 214 | compute / mixed / mixed |
| numa_43651:split16 (16+16) | 1e6 | 16 (8/8) | 117 | 1.595 s -> 12.0 GB/s (10%) | 1.058 s -> 30.2 GB/s (26%) | 0.516 s -> 30.7 GB/s (26%) | 128 / 85 / 179 | compute / mixed / mixed |
| numa_43652:close16 (32+0) | 1e6 | 16 (16/0) | 58 | 1.668 s -> 11.5 GB/s (20%) | 1.172 s -> 27.3 GB/s (47%) | 0.628 s -> 25.2 GB/s (43%) | 133 / 94 / 218 | compute / mixed / mixed |
| numa_43652:one16 (32+0) | 1e6 | 16 (16/0) | 58 | 1.663 s -> 11.5 GB/s (20%) | 1.177 s -> 27.2 GB/s (47%) | 0.630 s -> 25.1 GB/s (43%) | 133 / 94 / 219 | compute / mixed / mixed |
| numa_43651:close32 (16+16) | 1e6 | 32 (16/16) | 117 | 0.817 s -> 23.5 GB/s (20%) | 0.562 s -> 57.0 GB/s (49%) | 0.289 s -> 54.8 GB/s (47%) | 131 / 90 / 201 | compute / mixed / mixed |
| numa_43652:close32 (32+0) | 1e6 | 32 (32/0) | 89 | 0.880 s -> 21.8 GB/s (24%) | 0.596 s -> 53.7 GB/s (60%) | 0.313 s -> 50.5 GB/s (57%) | 141 / 95 / 218 | compute / BW / mixed |
| numa_43651:close16 (16+16) | 1e7 | 16 (16/0) | 58 | 16.372 s -> 11.7 GB/s (20%) | 12.587 s -> 25.4 GB/s (43%) | 4.836 s -> 25.6 GB/s (44%) | 131 / 101 / 215 | compute / mixed / mixed |
| numa_43651:one16 (16+16) | 1e7 | 16 (16/0) | 58 | 16.300 s -> 11.8 GB/s (20%) | 12.588 s -> 25.4 GB/s (43%) | 4.845 s -> 25.6 GB/s (44%) | 130 / 101 / 215 | compute / mixed / mixed |
| numa_43651:split16 (16+16) | 1e7 | 16 (8/8) | 117 | 15.905 s -> 12.1 GB/s (10%) | 11.211 s -> 28.5 GB/s (24%) | 4.098 s -> 30.2 GB/s (26%) | 127 / 90 / 182 | compute / compute / mixed |
| numa_43652:close16 (32+0) | 1e7 | 16 (16/0) | 58 | 16.412 s -> 11.7 GB/s (20%) | 12.496 s -> 25.6 GB/s (44%) | 4.903 s -> 25.3 GB/s (43%) | 131 / 100 / 218 | compute / mixed / mixed |
| numa_43652:one16 (32+0) | 1e7 | 16 (16/0) | 58 | 16.359 s -> 11.7 GB/s (20%) | 12.544 s -> 25.5 GB/s (44%) | 4.811 s -> 25.7 GB/s (44%) | 131 / 100 / 214 | compute / mixed / mixed |
| numa_43651:close32 (16+16) | 1e7 | 32 (16/16) | 117 | 8.327 s -> 23.1 GB/s (20%) | 6.367 s -> 50.3 GB/s (43%) | 2.481 s -> 49.9 GB/s (43%) | 133 / 102 / 221 | compute / mixed / mixed |
| numa_43652:close32 (32+0) | 1e7 | 32 (32/0) | 89 | 8.857 s -> 21.7 GB/s (24%) | 6.912 s -> 46.3 GB/s (52%) | 2.819 s -> 43.9 GB/s (49%) | 142 / 111 / 251 | compute / mixed / mixed |

Verdict: compute = below 25% of STREAM (more bandwidth would not help; the time goes into the libm calls of the byte-model table), mixed = 25-60%, BW = above 60% (bandwidth-bound). '-' = no STREAM run at that thread count / placement.

wrote results/bandwidth_43651_stream.png
