# Real-device results (AECMOS, 1-5, higher is better)

| split | system | FST echo | DT echo | DT other | NST other | score | FST ERLE (dB) |
|---|---|---|---|---|---|---|---|
| test | unprocessed | 1.88 | 2.33 | 4.06 | 4.02 | 3.072 | 0.0 |
| test | webrtc_aec3 | 4.27 | 4.26 | 2.57 | 3.24 | 3.584 | 22.3 |
| test | ours | 4.35 | 4.13 | 3.22 | 4.02 | 3.929 | 17.0 |
| test | ours_linear_only | 3.10 | 2.78 | 3.30 | 4.02 | 3.302 | 6.1 |
| test | ours_float32 | 4.35 | 4.13 | 3.22 | 4.02 | 3.929 | 17.0 |
| dev | ours | 4.33 | 4.02 | 3.16 | 4.05 | 3.891 | 17.4 |

Ours - AEC3 on test (paired bootstrap 95% interval):

- fst_echo: +0.08 [-0.12, +0.29]
- dt_echo: -0.13 [-0.24, -0.02]
- dt_other: +0.64 [+0.49, +0.79]
- nst_other: +0.78 [+0.47, +1.11]
- score: +0.35 [+0.24, +0.45]
