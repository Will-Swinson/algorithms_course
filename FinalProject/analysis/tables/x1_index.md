**X1: index configurations on ecoli (mean of 3 trials)**

| Configuration | Bytes/base | BWT+occ | Build from SA (s) | count µs/20-mer | locate µs/occ | Reads/s | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense, SA/32, packed | 25.53 | 25.00 | 0.19 | 7.8 | 5.7 | 2746 | 0.984 |
| checkpoint/32, SA/32, packed | 2.28 | 1.75 | 0.14 | 10.3 | 5.9 | 2383 | 0.984 |
| checkpoint/64, SA/32, packed | 1.91 | 1.38 | 0.15 | 10.6 | 5.9 | 2328 | 0.984 |
| checkpoint/128, SA/32, packed | 1.72 | 1.19 | 0.14 | 11.8 | 7.4 | 2230 | 0.984 |
| checkpoint/256, SA/32, packed | 1.63 | 1.09 | 0.14 | 15.0 | 9.7 | 1992 | 0.984 |
| wavelet, SA/32, packed | 1.00 | 0.47 | 0.18 | 38.8 | 20.9 | 1051 | 0.984 |
| checkpoint/64, SA/8, packed | 2.28 | 1.38 | 0.15 | 9.3 | 1.9 | 2471 | 0.984 |
| checkpoint/64, SA/16, packed | 2.03 | 1.38 | 0.15 | 9.6 | 3.2 | 2489 | 0.984 |
| checkpoint/64, SA/64, packed | 1.84 | 1.38 | 0.14 | 9.3 | 10.5 | 2260 | 0.984 |
| checkpoint/64, SA/128, packed | 1.81 | 1.38 | 0.14 | 9.5 | 21.3 | 1926 | 0.984 |
| checkpoint/64, SA/32, bytes | 2.66 | 1.38 | 0.13 | 9.5 | 5.7 | 2351 | 0.984 |
| wavelet, SA/128, packed (smallest) | 0.91 | 0.47 | 0.17 | 40.3 | 88.7 | 690 | 0.984 |
