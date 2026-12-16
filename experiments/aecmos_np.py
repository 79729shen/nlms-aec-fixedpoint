"""AECMOS, the official quality metric of the Microsoft AEC Challenge.

Same features and model as AECMOS/AECMOS_local/aecmos.py in
https://github.com/microsoft/AEC-Challenge (MIT License, Copyright (c)
Microsoft Corporation), rewritten with numpy instead of torch. Model:
Run_1663915512_Stage_0.onnx (16 kHz, with scenario markers), downloaded by
tools/fetch_aec_challenge.py.

score(talk_type, lpb, mic, enh) returns (echo_mos, other_mos) on a 1-5 scale:
    echo_mos   how well the echo is removed
    other_mos  how much the processing degrades everything else (speech, noise)
talk_type: "st" far-end single talk, "dt" double talk, "nst" near-end single talk.
As the AECMOS README asks for the ICASSP 2022 test set, only the part to be
rated is scored: the last half of a far-end single-talk clip, the last
(length_in_seconds - 15) / 2 seconds of a double-talk clip, and the whole of a
near-end single-talk clip (scored_part below).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FS = 16000
MODEL = Path(__file__).resolve().parent.parent / "data" / "aec_challenge" / "Run_1663915512_Stage_0.onnx"


class AECMOS:
    def __init__(self, model_path=MODEL):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), so)
        self.input_name = self.sess.get_inputs()[0].name
        self.sr, self.dft, self.hop, self.max_len = 16000, 512, 256, 20

    def _mel(self, s):
        import librosa
        m = librosa.feature.melspectrogram(y=s.astype(np.float32), sr=self.sr, n_fft=self.dft + 1,
                                           hop_length=self.hop, n_mels=160)
        return ((librosa.power_to_db(m, ref=np.max) + 40) / 40).T

    def score(self, talk_type, lpb, mic, enh):
        n = min(len(lpb), len(mic), len(enh), self.max_len * self.sr)
        lpb, mic, enh = (self._mel(np.asarray(v[:n], dtype=np.float32)) for v in (lpb, mic, enh))
        ne_st = 1 if talk_type == "nst" else 0
        fe_st = 1 if talk_type == "st" else 0
        mic = np.concatenate((mic, np.ones((20, mic.shape[1])) * (1 - fe_st), np.zeros((20, mic.shape[1]))), axis=0)
        lpb = np.concatenate((lpb, np.ones((20, lpb.shape[1])) * (1 - ne_st), np.zeros((20, lpb.shape[1]))), axis=0)
        enh = np.concatenate((enh, np.ones((20, enh.shape[1])), np.zeros((20, enh.shape[1]))), axis=0)
        feats = np.expand_dims(np.stack((lpb, mic, enh)).astype(np.float32), 0)
        out = self.sess.run([], {self.input_name: feats, "h0": np.zeros((4, 1, 64), np.float32)})[0]
        return float(out[0]), float(out[1])


def scored_part(scenario: str, n: int):
    """Part of a clip the challenge scores, and the AECMOS talk type."""
    if scenario == "farend-singletalk":
        return slice(n // 2, n), "st"
    if scenario == "doubletalk":
        return slice(n - int((n / FS - 15) / 2 * FS), n), "dt"
    return slice(0, n), "nst"
