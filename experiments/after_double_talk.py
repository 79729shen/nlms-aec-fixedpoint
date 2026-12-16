"""Details behind the listening notes and the re-convergence note (README section 5).

Prints, for scenario A:
  1. echo reduction in 250 ms windows (echo power / echo left), for NLMS + Geigel,
     Kalman + residual echo suppression, the full-covariance Kalman filter and
     NLMS + ideal detector;
  2. the Kalman filter's coefficient error per frequency band, just before
     double-talk, at its end and at 15.5 s;
  3. how the far-end speech and the echo left by the Kalman filter are spread
     over the same bands in the 15.5-15.75 s window.

Usage: python -m experiments.after_double_talk   (about half a minute)
"""

from __future__ import annotations

import numpy as np

from aec import nlms_float, to_q15
from aec import signals as S
from aec.fdkf import fdkf
from aec.kalman_full import kalman_full
from aec.res import apply_gains, res_gains
from experiments.run_all import (FDKF_A, FDKF_SMOOTH, FS, HANGOVER, KF, L, MU, RES_GAMMA, RES_GMIN,
                                 T_GEIGEL)

BANDS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
WIN = FS // 4                     # 250 ms
MIN_ECHO_DBFS = -60.0             # skip windows with (almost) no echo, as in figure 2


def db(p):
    return 10 * np.log10(p)


def band_error_db(h, w, nfft=1024):
    """Coefficient error |H - W|^2 / |H|^2 per band, in dB."""
    H, W = np.fft.rfft(h, nfft), np.fft.rfft(w, nfft)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(db(np.sum(np.abs(H[m] - W[m]) ** 2) / np.sum(np.abs(H[m]) ** 2)))
    return out


def band_share_db(seg):
    """Share of the segment's energy in each band, in dB (0 dB = all of it)."""
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / FS)
    return [db(X[(f >= lo) & (f < hi)].sum() / X.sum()) for lo, hi in BANDS]


def main():
    sc = S.double_talk_scenario(L=L)
    a, b = sc["seg"]["double"]
    N = len(sc["x"])
    xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
    h, echo = sc["h"], sc["echo"]
    oracle = np.zeros(N, dtype=bool)
    oracle[a:b] = True

    geigel = nlms_float(xf, df, L, mu=MU, dtd_threshold=T_GEIGEL, hangover=HANGOVER)
    ideal = nlms_float(xf, df, L, mu=MU, freeze_mask=oracle)
    k = fdkf(xf, df, L=L, A=FDKF_A, smooth=FDKF_SMOOTH)
    G = res_gains(k["e"], xf, k["P"], k["block"], gamma=RES_GAMMA, g_min=RES_GMIN)
    left = {
        "NLMS + Geigel": echo - geigel["y"],
        "Kalman + RES": apply_gains(echo - k["y"], G, k["block"]),
        "Kalman (full)": echo - kalman_full(xf, df, L=L, **KF)["y"],
        "NLMS + ideal": echo - ideal["y"],
    }

    print(f"Scenario A: double-talk {a / FS:.2f}-{b / FS:.2f} s, file {N / FS:.2f} s\n")
    print("1. Echo reduction per 250 ms window (dB); windows with echo below "
          f"{MIN_ECHO_DBFS:.0f} dBFS are skipped")
    print("   start (s)  echo (dBFS)  " + "  ".join(f"{k:>14s}" for k in left))
    for i in range(0, N - WIN + 1, WIN):
        pe = np.mean(echo[i:i + WIN] ** 2)
        if db(pe) < MIN_ECHO_DBFS:
            continue
        ers = [db(pe / np.mean(v[i:i + WIN] ** 2)) for v in left.values()]
        print(f"   {i / FS:9.2f}  {db(pe):11.1f}  " + "  ".join(f"{e:14.1f}" for e in ers))

    print("\n2. Kalman coefficient error per band (dB)")
    print("   " + " " * 22 + "  ".join(f"{lo}-{hi} Hz".rjust(12) for lo, hi in BANDS))
    t155 = int(15.5 * FS)
    for name, n in (("before double-talk", a), ("end of double-talk", b), ("at 15.5 s", t155)):
        w = fdkf(xf[:n], df[:n], L=L, A=FDKF_A, smooth=FDKF_SMOOTH)["w"]
        print(f"   {name:<22s}" + "  ".join(f"{v:12.1f}" for v in band_error_db(h, w)))

    seg = slice(t155, t155 + WIN)
    print("\n3. Share of energy per band in 15.5-15.75 s (dB, 0 = all of it)")
    print("   " + " " * 22 + "  ".join(f"{lo}-{hi} Hz".rjust(12) for lo, hi in BANDS))
    print("   far-end speech        " + "  ".join(f"{v:12.1f}" for v in band_share_db(sc["x"][seg])))
    print("   echo left (Kalman+RES)" + "  ".join(f"{v:12.1f}" for v in band_share_db(left["Kalman + RES"][seg])))


if __name__ == "__main__":
    main()
