# Multi-seed accuracy (accuracy_44724)

pf_track, 32 threads, 200 steps, ensemble 2000, resample parallel. Seeds: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 (10). mean +- sample sd [min, max] over seeds.

| configuration | seeds | position RMSE (m) | final position error (m) | impact-point error (m) | impact spread, 1 sigma radial (m) | resamples |
|---|---|---|---|---|---|---|
| N=1e5, 3 radars | 10 | 41 +- 6 [33, 53] | 22 +- 8 [15, 35] | 308 +- 138 [110, 527] | 646 +- 55 [571, 759] | 56 +- 6 [48, 67] |
| N=1e6, 3 radars | 10 | 39 +- 7 [29, 50] | 18 +- 8 [7, 30] | 189 +- 103 [16, 360] | 404 +- 22 [384, 460] | 46 +- 3 [42, 51] |
| N=1e5, 6 radars | 10 | 29 +- 2 [24, 32] | 15 +- 9 [7, 33] | 291 +- 155 [116, 548] | 484 +- 52 [422, 562] | 58 +- 6 [51, 70] |
| N=1e5, 12 radars | 10 | 22 +- 5 [16, 30] | 9 +- 4 [1, 14] | 176 +- 82 [61, 307] | 387 +- 68 [305, 513] | 62 +- 10 [50, 83] |

wrote results/accuracy_44724_accuracy.png
