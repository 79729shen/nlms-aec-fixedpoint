"""Why keep the full covariance? (README section 6)

1. Least-squares bound. Fit the 512 coefficients by least squares to the
   microphone signal before double-talk only, keep that filter fixed, and
   measure the echo reduction during double-talk and in the last 2 s. No
   adaptive filter is involved: this shows how much the signal before
   double-talk can tell about the echo path. (A small ridge term, 1e-6 of
   the mean input power, keeps the solution finite at frequencies that the
   speech does not excite.)
2. The frequency-domain Kalman filter on scenario A with its state
   transition factor A closer and closer to 1. If its uncertainty P were
   right, A = 1 would lead to the least-squares solution.

Usage: python -m experiments.why_full_kalman   (about half a minute)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from aec import metrics as M
from aec import signals as S
from aec import to_q15
from aec.fdkf import fdkf
from experiments.run_all import FDKF_SMOOTH, FS, L, STEADY

RIDGE = 1e-6
A_VALUES = (0.9998, 0.9999, 0.99999, 1.0)


def least_squares_filter(x, d, n_end, chunk=4000):
    """Minimise sum (d - w^T x)^2 over samples 0 .. n_end - 1."""
    rows = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(L - 1), x]), L)
    R = np.zeros((L, L))
    p = np.zeros(L)
    for s in range(0, n_end, chunk):
        X = rows[s:min(s + chunk, n_end), ::-1]          # row n is [x(n), x(n-1), ...]
        R += X.T @ X
        p += X.T @ d[s:min(s + chunk, n_end)]
    return np.linalg.solve(R + RIDGE * np.trace(R) / L * np.eye(L), p)


def main():
    print("1. Least-squares fit to the signal before double-talk, then kept fixed")
    for name, sc in (("A", S.double_talk_scenario(L=L)), ("B", S.double_talk_scenario(L=L, **S.SCENARIO_B))):
        a, b = sc["seg"]["double"]
        n = len(sc["x"])
        xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
        w = least_squares_filter(xf, df, a)
        left = sc["echo"] - lfilter(w, 1.0, xf)
        print(f"   scenario {name}: double-talk {M.power_ratio_db(sc['echo'][a:b], left[a:b]):.1f} dB, "
              f"last 2 s {M.power_ratio_db(sc['echo'][n - STEADY:], left[n - STEADY:]):.1f} dB")

    print("2. Frequency-domain Kalman filter (no suppressor), scenario A")
    sc = S.double_talk_scenario(L=L)
    a, b = sc["seg"]["double"]
    xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
    for A in A_VALUES:
        left = sc["echo"] - fdkf(xf, df, L=L, A=A, smooth=FDKF_SMOOTH)["y"]
        print(f"   A = {A:<7}: single-talk {M.power_ratio_db(sc['echo'][a - STEADY:a], left[a - STEADY:a]):.1f} dB, "
              f"double-talk {M.power_ratio_db(sc['echo'][a:b], left[a:b]):.1f} dB")


if __name__ == "__main__":
    main()
