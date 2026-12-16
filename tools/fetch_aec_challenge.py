"""Download the real-device recordings used in experiments/real_device.py.

    python -m tools.fetch_aec_challenge

Source: Microsoft AEC Challenge (https://github.com/microsoft/AEC-Challenge),
ICASSP 2022 blind test set: loopback (lpb, what the loudspeaker played) and
microphone (mic) recordings made on many real devices. The clip list is in
experiments/real_device_clips.json (200 clips, about 440 MB at 48 kHz).
The recordings are not part of this project; they are downloaded from the
challenge repository and used under its terms. The AECMOS model (the
challenge's official quality metric) is downloaded the same way.

Output (git-ignored): data/aec_challenge/
    raw48/            original 48 kHz files
    clips16/*.npz     lpb and mic at 16 kHz (float32), same length
    Run_1663915512_Stage_0.onnx   AECMOS model, 16 kHz, with scenario markers
"""

from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "aec_challenge"
MEDIA = "https://media.githubusercontent.com/media/microsoft/AEC-Challenge/main/"
MODEL = ("https://raw.githubusercontent.com/microsoft/AEC-Challenge/main/"
         "AECMOS/AECMOS_local/Run_1663915512_Stage_0.onnx")


def clips():
    return json.loads((ROOT / "experiments" / "real_device_clips.json").read_text())["clips"]


def _get(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    if tmp.stat().st_size < 1000:
        raise RuntimeError(f"{url}: got a Git LFS pointer or an error page, not audio")
    tmp.rename(dest)


def _read48(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    if fs != 48000:
        raise ValueError(f"{path.name}: expected 48 kHz, got {fs}")
    x = x[:, 0] if x.ndim > 1 else x
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float64) / 2147483648.0
    else:
        x = x.astype(np.float64)
    return resample_poly(x, 1, 3)


def main() -> None:
    raw = OUT / "raw48"
    c16 = OUT / "clips16"
    raw.mkdir(parents=True, exist_ok=True)
    c16.mkdir(parents=True, exist_ok=True)
    _get(MODEL, OUT / "Run_1663915512_Stage_0.onnx")
    todo = [(MEDIA + c[k], raw / Path(c[k]).name) for c in clips() for k in ("lpb", "mic")]
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda a: _get(*a), todo), 1):
            if i % 50 == 0:
                print(f"downloaded {i}/{len(todo)}", flush=True)
    for c in clips():
        dest = c16 / f"{c['name']}.npz"
        if dest.exists():
            continue
        lpb = _read48(raw / Path(c["lpb"]).name)
        mic = _read48(raw / Path(c["mic"]).name)
        n = min(len(lpb), len(mic))
        np.savez(dest, lpb=lpb[:n].astype(np.float32), mic=mic[:n].astype(np.float32))
    print(f"{len(clips())} clips ready in {c16}")


if __name__ == "__main__":
    sys.exit(main())
