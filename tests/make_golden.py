"""Regenerate tests/golden/kat_v1.npz (known-answer regression vector).

The expected outputs come from aec.nlms_fixed, which is itself checked
bit-exactly against the independent integer reference in tests/reference.py.
Run only when the arithmetic is changed on purpose:  python -m tests.make_golden
"""

from pathlib import Path

import numpy as np

from aec import nlms_fixed, to_q15
from tests.reference import nlms_fixed_reference

OUT = Path(__file__).parent / "golden" / "kat_v1.npz"


def main():
    rng = np.random.default_rng(20261216)
    n, L = 2000, 32
    xf = rng.standard_normal(n) * 0.12
    h = rng.standard_normal(L) * np.exp(-np.arange(L) / 8.0) * 0.1
    df = np.convolve(xf, h)[:n] + rng.standard_normal(n) * 0.002
    df[1200:1500] += rng.standard_normal(300) * 0.2      # near-end burst
    x, d = to_q15(xf), to_q15(df)
    par = dict(L=L, mu_q15=16384, delta_int=1 << 24, thr_q15=16384, hangover=64)
    out = dict(x=x, d=d, **par)
    for F in (15, 23):
        r = nlms_fixed(x, d, L, mu_q15=par["mu_q15"], coef_frac_bits=F, delta_int=par["delta_int"],
                       dtd_threshold_q15=par["thr_q15"], hangover=par["hangover"])
        e, y, w, frozen = nlms_fixed_reference(x, d, L, par["mu_q15"], F, par["delta_int"],
                                               par["thr_q15"], par["hangover"])
        assert r["e"].tolist() == e and r["w"].tolist() == w and r["frozen"].tolist() == frozen
        out[f"e_F{F}"] = r["e"]
        out[f"w_F{F}"] = r["w"]
        out["frozen"] = r["frozen"]
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **out)
    frozen = out["frozen"]
    # the vector must exercise both branches: adapting and frozen
    assert 200 < frozen.sum() < n // 2, frozen.sum()
    print("wrote", OUT, "frozen samples:", int(frozen.sum()), "of", n)


if __name__ == "__main__":
    main()
