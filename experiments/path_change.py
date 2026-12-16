"""What happens when the echo path changes? (README section 6)

Far-end speech of scenario A with no near-end speech. After 8 s the echo
path is replaced by a different one (other delay, decay and coefficients),
as if the device had been moved. The script prints the echo reduction in
every second for

    NLMS without a detector
    the frequency-domain Kalman filter
    the full-covariance Kalman filter without its shadow filter
    the full-covariance Kalman filter with its shadow filter

and the times at which the shadow filter restarted the Kalman filter.

Usage: python -m experiments.path_change   (about one minute)
"""

from __future__ import annotations

import numpy as np

from aec import metrics as M
from aec import nlms_float, to_q15
from aec import signals as S
from aec.fdkf import fdkf
from aec.kalman_full import kalman_full
from experiments.run_all import FDKF_A, FDKF_SMOOTH, FS, KF, L, MU

CHANGE_S = 8


def scenario():
    x = S.set_rms_dbfs(S.load_clip(S.FAR_END_CLIP), -26.0)
    n, c = len(x), CHANGE_S * FS
    h1 = S.synthetic_echo_path(L, seed=1)
    h2 = S.synthetic_echo_path(L, delay_ms=3.0, decay_ms=5.0, seed=7)
    echo = np.concatenate([np.convolve(x, h1)[:c], np.convolve(x, h2)[c:n]])
    noise = S.white_noise(n, 10 * np.log10(np.mean(echo**2)) - 35.0, 101)
    return x, echo, echo + noise


def per_second(echo, left):
    return [M.power_ratio_db(echo[t * FS:(t + 1) * FS], left[t * FS:(t + 1) * FS])
            for t in range(len(echo) // FS)]


def main():
    x, echo, d = scenario()
    xf, df = to_q15(x) / 32768.0, to_q15(d) / 32768.0
    full = kalman_full(xf, df, L=L, **KF)
    runs = [
        ("NLMS, no detector", df - nlms_float(xf, df, L, mu=MU)["e"], None),
        ("Kalman, frequency domain", fdkf(xf, df, L=L, A=FDKF_A, smooth=FDKF_SMOOTH)["y"], None),
        ("Kalman, full, no shadow", kalman_full(xf, df, L=L, shadow_mu=None, **KF)["y"], None),
        ("Kalman, full, with shadow", full["y"], full["resets"]),
    ]
    print(f"echo path changes at {CHANGE_S} s; echo reduction (dB) in each second")
    print(" " * 27 + " ".join(f"{t:>4d}" for t in range(len(x) // FS)))
    for name, y, resets in runs:
        print(f"{name:<27}" + " ".join(f"{v:4.0f}" for v in per_second(echo, echo - y)))
        if resets is not None:
            print(f"{'':<27}restarted at " + ", ".join(f"{r / FS:.2f} s" for r in resets))


if __name__ == "__main__":
    main()
