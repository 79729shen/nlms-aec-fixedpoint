"""How the Kalman filter settings were chosen (README section 5).

Scenario A only (scenario B is kept for the hold-out check). For every pair of
state transition A and smoothing of the output power (used for the near-end
estimate Psi_S), it runs the frequency-domain Kalman filter followed by the
residual echo suppressor and prints:
    double-talk echo reduction, near-end PESQ (if installed),
    single-talk echo reduction (4-6 s) and echo reduction in the last 2 s.

Rule used: the largest double-talk echo reduction among the settings whose
near-end PESQ is at least 4.0 and whose single-talk echo reduction is at least
35 dB (NLMS + Geigel reaches 37.1 dB there), so that double-talk is not bought
with slow convergence or a damaged near-end voice.

Usage: python -m experiments.tune_kalman   (about one minute)
"""

from __future__ import annotations

import itertools

from aec import metrics as M
from aec import signals as S
from aec import to_q15
from aec.fdkf import fdkf
from aec.res import apply_gains, res_gains
from experiments.run_all import FS, L, RES_GAMMA, RES_GMIN, STEADY, pesq

A_VALUES = (0.9995, 0.9997, 0.9998, 0.9999)
SMOOTH_VALUES = (0.5, 0.7, 0.8, 0.85, 0.9)


def main():
    sc = S.double_talk_scenario(L=L)
    a, b = sc["seg"]["double"]
    n = len(sc["x"])
    xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
    echo, near = sc["echo"], sc["near"]
    st, dt, end = slice(a - STEADY, a), slice(a, b), slice(n - STEADY, n)
    rows = []
    print("       A  smoothing  double-talk echo red.  PESQ  single-talk echo red.  last 2 s")
    for A, sm in itertools.product(A_VALUES, SMOOTH_VALUES):
        k = fdkf(xf, df, L=L, A=A, smooth=sm)
        G = res_gains(k["e"], xf, k["P"], k["block"], gamma=RES_GAMMA, g_min=RES_GMIN)
        e = apply_gains(k["e"], G, k["block"])
        left = apply_gains(echo - k["y"], G, k["block"])
        r = (M.power_ratio_db(echo[dt], left[dt]),
             pesq(FS, near[dt], e[dt], "wb") if pesq is not None else float("nan"),
             M.power_ratio_db(echo[st], left[st]), M.power_ratio_db(echo[end], left[end]))
        rows.append(((A, sm), r))
        print(f"  {A:.4f}  {sm:9.2f}  {r[0]:21.1f}  {r[1]:4.2f}  {r[2]:21.1f}  {r[3]:8.1f}")
    ok = [x for x in rows if x[1][1] >= 4.0 and x[1][2] >= 35.0]
    best = max(ok, key=lambda x: x[1][0]) if ok else None
    print("chosen (rule in the module docstring):", best[0] if best else "none")


if __name__ == "__main__":
    main()
