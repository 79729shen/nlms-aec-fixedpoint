"""How the settings of aec/realtime.py were chosen: dev clips only.

    python -m experiments.tune_real_device        # about 30 min on 2 cores

Uses the 50 "dev" recordings of experiments/real_device_clips.json (20 far-end
single talk, 20 double talk, 10 near-end single talk); the 150 test clips are
never touched here. Selection rule: the highest dev score, the mean of the
four AECMOS numbers (far-end echo, double-talk echo, double-talk other,
near-end other). Three stages, each starting from the winner of the last:

1. linear filter: Kalman (FDKF) state transition A and uncertainty floor,
   and the two-path time-domain NLMS as the alternative, all with a mild
   suppressor (the shadow filter is always on: it is there for robustness,
   see tests/test_realtime.py, not for the score);
2. suppressor strength: over-estimation gamma, gain floor g_min, how much of
   the background noise is kept;
3. suppressor time behaviour, jointly with gamma: smoothing of the output
   power and the decay of the residual-echo estimate (the room's
   reverberation tail: -60 dB in 0.3 s or 0.6 s).

Writes results/tune_real_device.json and prints the tables.
"""

from __future__ import annotations

import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import real_device as RD  # noqa: E402

MILD_RES = dict(gamma=1.0, g_min=0.1, smooth=0.5, decay_db_per_s=-200.0, noise_keep=1.0)


def job(args):
    cfg, c = args
    RD.SYSTEMS["_cfg"] = cfg
    r = RD.job(("_cfg", c))
    return r


def score_all(cfgs, dev, procs=2):
    tasks = [(cfg, c) for cfg in cfgs.values() for c in dev]
    with Pool(procs) as p:
        rows = p.map(job, tasks, chunksize=1)
    n = len(dev)
    return {k: RD.summarise(rows[i * n:(i + 1) * n]) for i, k in enumerate(cfgs)}


def show(title, res):
    print(f"\n{title}")
    print(f"{'setting':34s} {'FSTecho':>8s} {'DTecho':>7s} {'DTother':>8s} {'NSTother':>9s} {'score':>6s}")
    for k, s in res.items():
        print(f"{k:34s} {s['fst_echo']:8.2f} {s['dt_echo']:7.2f} {s['dt_other']:8.2f} {s['nst_other']:9.2f} {s['score']:6.3f}")


def best(res):
    return max(res, key=lambda k: res[k]["score"])


def main():
    dev = [c for c in RD.clips() if c["split"] == "dev"]
    log = {}

    lin = {}
    for A, pf in itertools.product((0.98, 0.99, 0.995, 0.999), (0.01, 0.1)):
        lin[f"fdkf A={A} floor={pf}"] = dict(linear="fdkf", linear_kw=dict(A=A, p_floor=pf, shadow=True))
    lin["two-path NLMS mu=0.5"] = dict(linear="nlms2", linear_kw=dict(mu=0.5))
    lin["two-path NLMS mu=0.3"] = dict(linear="nlms2", linear_kw=dict(mu=0.3))
    for v in lin.values():
        v["res_kw"] = dict(MILD_RES)
    r1 = score_all(lin, dev)
    show("1. linear filter (mild suppressor)", r1)
    k1 = best(r1)
    log["stage1"] = {"results": r1, "chosen": k1}

    base = {k: v for k, v in lin[k1].items() if k != "res_kw"}
    st2 = {}
    for g, gm, nk in itertools.product((1.0, 2.0, 3.0, 4.0, 6.0), (0.1, 0.03, 0.01), (1.0, 0.5)):
        st2[f"gamma={g} g_min={gm} noise_keep={nk}"] = dict(base, res_kw=dict(MILD_RES, gamma=g, g_min=gm, noise_keep=nk))
    r2 = score_all(st2, dev)
    show("2. suppressor strength", r2)
    k2 = best(r2)
    log["stage2"] = {"results": r2, "chosen": k2}

    res2 = st2[k2]["res_kw"]
    st3 = {}
    for g, sm, dec in itertools.product((2.0, 3.0, 4.0, 6.0), (0.5, 0.7, 0.8), (-200.0, -100.0)):
        st3[f"gamma={g} smooth={sm} tail={-60 / dec:.1f}s"] = dict(
            base, res_kw=dict(res2, gamma=g, smooth=sm, decay_db_per_s=dec))
    r3 = score_all(st3, dev)
    show("3. suppressor time behaviour", r3)
    k3 = best(r3)
    log["stage3"] = {"results": r3, "chosen": k3, "settings": st3[k3]}
    print(f"\nchosen: {k3}\n{json.dumps(st3[k3])}")
    (ROOT / "results" / "tune_real_device.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
