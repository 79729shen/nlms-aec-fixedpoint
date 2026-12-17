"""Real-device evaluation of the streaming canceller (aec/realtime.py).

    python -m tools.fetch_aec_challenge        # once: recordings + AECMOS model
    python -m experiments.real_device          # writes results/real_device.*

Data: 200 real recordings from the Microsoft AEC Challenge ICASSP 2022 test
set (experiments/real_device_clips.json). 50 "dev" clips were used to choose
every setting of aec/realtime.py (experiments/tune_real_device.py); the 150
"test" clips below were not looked at before the settings were fixed.

Metric: AECMOS, the challenge's own model of listener ratings (1-5):
    far-end single talk  echo MOS        (is the echo gone?)
    double talk          echo MOS and other MOS (echo gone, near end intact?)
    near-end single talk other MOS       (is the talker left alone?)
score = mean of those four numbers. Also: echo reduction (ERLE) in far-end
single talk, measured as microphone power / output power on the scored part.

Systems: the unprocessed microphone; WebRTC AEC3 through the LiveKit SDK
(default settings, echo cancellation only) as an industry reference; this
project's canceller, also without its suppressor and in float32.
Differences ours - AEC3 come with a paired bootstrap 95% interval over clips.
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aec import realtime as RT  # noqa: E402
from experiments import webrtc_aec3  # noqa: E402
from experiments.aecmos_np import AECMOS, scored_part  # noqa: E402

CLIPS16 = ROOT / "data" / "aec_challenge" / "clips16"
RES = ROOT / "results"
FIG = RES / "figures"
FS = 16000
SCEN = ("farend-singletalk", "doubletalk", "nearend-singletalk")
C_BLUE, C_ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

SYSTEMS = {
    "unprocessed": None,
    "webrtc_aec3": None,
    "ours": {},
    "ours_linear_only": {"use_res": False},
    "ours_float32": {"dtype": "float32"},
}

_mos = None


def clips():
    return json.loads((ROOT / "experiments" / "real_device_clips.json").read_text())["clips"]


def load(name):
    z = np.load(CLIPS16 / f"{name}.npz")
    return z["lpb"].astype(np.float64), z["mic"].astype(np.float64)


def process(system, x, d):
    if system == "unprocessed":
        return d.copy(), {}
    if system == "webrtc_aec3":
        return webrtc_aec3.run_aec3(x, d), {}
    e, ec = RT.run(x, d, **SYSTEMS[system])
    return e, {"delay_ms": None if ec.delay_est.delay is None else ec.delay_est.delay / 16,
               "lock_s": None if ec.lock_block is None else ec.lock_block * ec.B / FS,
               "realigns": ec.realigns, "shadow_copies": ec.aec.copies_to_main}


def job(args):
    global _mos
    system, c = args
    if _mos is None:
        _mos = AECMOS()
    x, d = load(c["name"])
    part, tt = scored_part(c["scenario"], len(d))
    t = time.perf_counter()
    e, info = process(system, x, d)
    sec = time.perf_counter() - t
    echo, other = _mos.score(tt, x[part], d[part], e[part])
    erle = 10 * np.log10(np.sum(d[part] ** 2) / (np.sum(e[part] ** 2) + 1e-30))
    return {"system": system, "name": c["name"], "scenario": c["scenario"], "movement": c["movement"],
            "split": c["split"], "echo_mos": echo, "other_mos": other, "erle_db": erle,
            "realtime_factor": sec / (len(d) / FS), **info}


def components(rows):
    g = lambda sc, f: [r[f] for r in rows if r["scenario"] == sc]
    return {"fst_echo": g(SCEN[0], "echo_mos"), "dt_echo": g(SCEN[1], "echo_mos"),
            "dt_other": g(SCEN[1], "other_mos"), "nst_other": g(SCEN[2], "other_mos")}


def summarise(rows):
    c = components(rows)
    s = {k: float(np.mean(v)) for k, v in c.items()}
    s["score"] = float(np.mean([s[k] for k in c]))
    fst = [r for r in rows if r["scenario"] == SCEN[0]]
    s["fst_erle_db"] = float(np.mean([r["erle_db"] for r in fst]))
    for mv, tag in ((True, "movement"), (False, "static")):
        s[f"fst_echo_{tag}"] = float(np.mean([r["echo_mos"] for r in fst if r["movement"] == mv]))
        s[f"dt_echo_{tag}"] = float(np.mean([r["echo_mos"] for r in rows
                                             if r["scenario"] == SCEN[1] and r["movement"] == mv]))
    s["clips"] = {sc: sum(r["scenario"] == sc for r in rows) for sc in SCEN}
    return s


def paired_bootstrap(rows_a, rows_b, n_boot=4000, seed=0):
    """95% interval of mean(a - b) per component and for the score (clips resampled per scenario)."""
    rng = np.random.default_rng(seed)
    ca, cb = components(rows_a), components(rows_b)
    diffs = {k: np.asarray(ca[k]) - np.asarray(cb[k]) for k in ca}
    per = {"fst_echo": SCEN[0], "dt_echo": SCEN[1], "dt_other": SCEN[1], "nst_other": SCEN[2]}
    idx = {sc: [rng.integers(0, len(diffs[k]), (n_boot, len(diffs[k])))
                for k in diffs if per[k] == sc][0] for sc in SCEN}
    boot = {k: diffs[k][idx[per[k]]].mean(axis=1) for k in diffs}
    boot["score"] = np.mean([boot[k] for k in diffs], axis=0)
    out = {}
    for k, b in boot.items():
        mean = float(np.mean(diffs[k])) if k in diffs else float(np.mean([np.mean(diffs[j]) for j in diffs]))
        out[k] = {"mean": mean, "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    return out


def figure(summary):
    keys = [("fst_echo", "Far-end single talk\necho MOS"), ("dt_echo", "Double talk\necho MOS"),
            ("dt_other", "Double talk\nother MOS"), ("nst_other", "Near-end single talk\nother MOS")]
    xs = np.arange(len(keys))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 3.4), dpi=200)
    u = [summary["unprocessed"][k] for k, _ in keys]
    a = [summary["webrtc_aec3"][k] for k, _ in keys]
    o = [summary["ours"][k] for k, _ in keys]
    ax.bar(xs - w / 2 - 0.01, a, w, color=C_ORANGE, label="WebRTC AEC3 (reference)")
    ax.bar(xs + w / 2 + 0.01, o, w, color=C_BLUE, label="This project (streaming, float32-ready)")
    for i, v in enumerate(u):
        ax.plot([i - w - 0.05, i + w + 0.05], [v, v], color=INK2, linewidth=1.4, linestyle=(0, (4, 3)),
                label="Unprocessed microphone" if i == 0 else None)
    for i, (va, vo) in enumerate(zip(a, o)):
        ax.text(i - w / 2 - 0.01, va + 0.06, f"{va:.2f}", ha="center", fontsize=8, color=INK2)
        ax.text(i + w / 2 + 0.01, vo + 0.06, f"{vo:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels([t for _, t in keys], fontsize=8.5)
    ax.set_ylim(1, 5.4)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_ylabel("AECMOS score (1–5)", color=INK2, fontsize=9)
    ax.set_title("Real devices: 150 held-out recordings, AEC Challenge test set (AECMOS, higher is better)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5_real_device.png")
    plt.close(fig)


def main(procs: int = 2):
    all_clips = clips()
    missing = [c["name"] for c in all_clips if not (CLIPS16 / f"{c['name']}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips missing; run: python -m tools.fetch_aec_challenge")
    systems = [s for s in SYSTEMS if s != "webrtc_aec3" or webrtc_aec3.available()]
    tasks = [(s, c) for s in systems for c in all_clips if c["split"] == "test"]
    tasks += [("ours", c) for c in all_clips if c["split"] == "dev"]
    with Pool(procs) as p:
        rows = p.map(job, tasks, chunksize=1)
    summary = {"test": {}, "dev": {}}
    for split in ("test", "dev"):
        for s in systems:
            r = [x for x in rows if x["system"] == s and x["split"] == split]
            if r:
                summary[split][s] = summarise(r)
    test = lambda s: [x for x in rows if x["system"] == s and x["split"] == "test"]
    out = {"data": "Microsoft AEC Challenge ICASSP 2022 blind test set, real devices; see experiments/real_device_clips.json",
           "aec3": webrtc_aec3.version() if "webrtc_aec3" in systems else None,
           "summary": summary, "per_clip": rows}
    if "webrtc_aec3" in systems:
        out["ours_minus_aec3_test"] = paired_bootstrap(test("ours"), test("webrtc_aec3"))
        figure(summary["test"])
    out["ours_float32_minus_float64_test"] = paired_bootstrap(test("ours_float32"), test("ours"))
    RES.mkdir(exist_ok=True)
    (RES / "real_device.json").write_text(json.dumps(out, indent=1))
    lines = ["# Real-device results (AECMOS, 1-5, higher is better)", "",
             "| split | system | FST echo | DT echo | DT other | NST other | score | FST ERLE (dB) |",
             "|---|---|---|---|---|---|---|---|"]
    for split in ("test", "dev"):
        for s, v in summary[split].items():
            lines.append(f"| {split} | {s} | {v['fst_echo']:.2f} | {v['dt_echo']:.2f} | {v['dt_other']:.2f} | "
                         f"{v['nst_other']:.2f} | {v['score']:.3f} | {v['fst_erle_db']:.1f} |")
    if "ours_minus_aec3_test" in out:
        lines += ["", "Ours - AEC3 on test (paired bootstrap 95% interval):", ""]
        for k, v in out["ours_minus_aec3_test"].items():
            lines.append(f"- {k}: {v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")
    (RES / "real_device.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
