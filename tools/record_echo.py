"""Record a real echo path with a PC loudspeaker and microphone.

Plays a known far-end signal (a noise burst, then speech) through the
loudspeaker and records the microphone at the same time, in one full-duplex
stream, so both recordings share the same start.

    pip install sounddevice
    python -m tools.record_echo

Output in data/real/:
    played.wav   what was sent to the loudspeaker (16-bit)
    mic.wav      what the microphone recorded (16-bit)
    info.json    devices, levels and the measured delay

Keep the room quiet and do not talk during the recording (about 25 s).
"""

from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, resample_poly

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "real"
FAR_CLIP = ROOT / "data" / "3436-172162-0000.wav"

SIL1, NOISE, SIL2, SIL3 = 1.0, 3.0, 1.0, 1.5   # seconds
LEVEL_DBFS = -20.0                             # RMS of the noise burst and of the speech


def _db(v):
    return 10 * np.log10(np.mean(np.asarray(v, dtype=np.float64) ** 2) + 1e-20)


def build_signal(fs: int):
    """Silence, white-noise burst, silence, far-end speech, silence (mono, float)."""
    fs_in, s = wavfile.read(FAR_CLIP)
    s = s.astype(np.float64) / 32768.0
    r = Fraction(fs, fs_in)
    s = resample_poly(s, r.numerator, r.denominator)
    g = 10 ** (LEVEL_DBFS / 20)
    s *= g / np.sqrt(np.mean(s**2))
    rng = np.random.default_rng(0)
    nz = rng.standard_normal(int(NOISE * fs)) * g
    ramp = int(0.01 * fs)
    nz[:ramp] *= np.linspace(0, 1, ramp)
    nz[-ramp:] *= np.linspace(1, 0, ramp)
    parts = [np.zeros(int(SIL1 * fs)), nz, np.zeros(int(SIL2 * fs)), s, np.zeros(int(SIL3 * fs))]
    sig = np.concatenate(parts)
    marks = {"noise": (int(SIL1 * fs), int((SIL1 + NOISE) * fs)),
             "speech": (int((SIL1 + NOISE + SIL2) * fs), int((SIL1 + NOISE + SIL2) * fs) + len(s))}
    return np.clip(sig, -0.99, 0.99), marks


def analyse(played, mic, fs, marks, max_delay_s=0.5):
    """Levels, clipping and the loudspeaker-to-microphone delay."""
    a, b = marks["noise"]
    ref = played[a:b]
    seg = mic[a:b + int(max_delay_s * fs)]
    c = correlate(seg, ref, mode="valid", method="fft")   # lag 0 .. max_delay
    lag = int(np.argmax(np.abs(c)))
    norm = np.sqrt(np.sum(ref**2) * np.sum(mic[a + lag:b + lag] ** 2)) + 1e-20
    sa, sb = marks["speech"]
    noise_db = float(_db(mic[int(0.1 * fs):int(0.9 * SIL1 * fs)]))
    echo_db = float(_db(mic[sa:sb]))
    burst_db = float(_db(mic[a + lag:b + lag]))
    return {
        "delay_ms": round(1000 * lag / fs, 2),
        "noise_correlation": round(float(np.abs(c[lag]) / norm), 3),
        "mic_peak": round(float(np.max(np.abs(mic))), 4),
        "mic_noise_dbfs": round(noise_db, 1),
        "mic_echo_dbfs": round(echo_db, 1),
        "echo_to_noise_db": round(echo_db - noise_db, 1),
        "burst_to_noise_db": round(burst_db - noise_db, 1),
    }


def _pick(sd, kind):
    default_in, default_out = sd.default.device
    default = default_in if kind == "input" else default_out
    api = sd.query_devices(default)["hostapi"] if default is not None and default >= 0 else 0
    devs = [(i, d) for i, d in enumerate(sd.query_devices())
            if d["hostapi"] == api and d[f"max_{kind}_channels"] > 0]
    label = "麥克風" if kind == "input" else "喇叭"
    print(f"\n可用的{label}：")
    for i, d in devs:
        mark = "  ← 預設" if i == default else ""
        print(f"  {i:3d}: {d['name']}{mark}")
    ans = input(f"請輸入{label}的編號（直接按 Enter 使用預設）：").strip()
    return default if ans == "" else int(ans)


def main():
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("找不到 sounddevice，請先執行：pip install sounddevice")

    mic_dev = _pick(sd, "input")
    spk_dev = _pick(sd, "output")
    fs = None
    for cand in (48000, 44100):
        try:
            sd.check_input_settings(device=mic_dev, samplerate=cand, channels=1)
            sd.check_output_settings(device=spk_dev, samplerate=cand)
            fs = cand
            break
        except Exception:
            continue
    if fs is None:
        sys.exit("麥克風或喇叭不支援 48000 / 44100 Hz，請換一個裝置。")

    sig, marks = build_signal(fs)
    out_ch = min(2, sd.query_devices(spk_dev)["max_output_channels"])
    out = np.tile(sig[:, None], (1, out_ch)).astype(np.float32)

    print(f"\n取樣率 {fs} Hz，錄音長度約 {len(sig) / fs:.0f} 秒。")
    print("請保持安靜、不要說話。3 秒後開始……")
    time.sleep(3)
    rec = sd.playrec(out, samplerate=fs, channels=1, device=(mic_dev, spk_dev), dtype="float32")
    sd.wait()
    mic = rec[:, 0].astype(np.float64)

    info = analyse(sig, mic, fs, marks)
    info.update({"fs": fs, "mic_device": sd.query_devices(mic_dev)["name"],
                 "speaker_device": sd.query_devices(spk_dev)["name"],
                 "marks_samples": marks, "level_dbfs": LEVEL_DBFS})
    OUT.mkdir(parents=True, exist_ok=True)
    wavfile.write(OUT / "played.wav", fs, np.round(sig * 32767).astype(np.int16))
    wavfile.write(OUT / "mic.wav", fs, np.round(np.clip(mic, -1, 1) * 32767).astype(np.int16))
    (OUT / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n錄音完成，存在 data\\real\\。量測結果：")
    for k in ("delay_ms", "mic_peak", "mic_noise_dbfs", "mic_echo_dbfs", "echo_to_noise_db", "burst_to_noise_db"):
        print(f"  {k}: {info[k]}")
    if info["mic_peak"] >= 0.98:
        print("警告：麥克風訊號接近滿刻度，可能有削峰。請把喇叭音量調小一點再錄一次。")
    if info["echo_to_noise_db"] < 15:
        print("警告：回音比背景雜音大不到 15 dB。請把喇叭音量調大，或讓麥克風靠近喇叭，再錄一次。")
    if info["burst_to_noise_db"] < 10:
        print("警告：麥克風幾乎沒有收到喇叭的聲音。請確認選對裝置、喇叭有聲音。")


if __name__ == "__main__":
    main()
