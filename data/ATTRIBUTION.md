# Audio attribution

## LibriSpeech (CC BY 4.0)

Three of the speech clips come from the LibriSpeech corpus (SLR12),
https://www.openslr.org/12/, licensed under CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/. They were obtained through the
librosa example-data collection (https://github.com/librosa/data).

| File | Role | Source recording |
|---|---|---|
| `3436-172162-0000.wav` | scenario A far-end talker | "The Age of Chivalry", chapter IX: The Adventure of the Cart, read by Anders Lankford |
| `198-209-0000.wav` | scenario B far-end talker | "Sense and Sensibility", Chapter 18, by Jane Austen, read by Heather Barnett |
| `5703-47212-0000.wav` | scenario B near-end talker | "The Ashiel Mystery: A Detective Story", chapter XVI, read by Garth Comira |

Recording descriptions follow the librosa example-data index (`libri1`, `libri2`, `libri3`).

Changes made: resampled from 22.05 kHz to 16 kHz and stored as 16-bit mono WAV.

## LJ Speech (public domain)

| File | Role | Source recording |
|---|---|---|
| `LJ001-0005.wav` | scenario A near-end talker | LJ Speech Dataset, clip LJ001-0005, read by Linda Johnson |

The LJ Speech Dataset (Keith Ito and Linda Johnson, 2017),
https://keithito.com/LJ-Speech-Dataset/, is in the public domain in the US;
the recordings were made by Linda Johnson for the LibriVox project. The clip was
taken from the copy kept in the Coqui TTS test data
(https://github.com/coqui-ai/TTS, `tests/data/ljspeech/wavs/LJ001-0005.wav`).
Transcript: "the invention of movable metal letters in the middle of the
fifteenth century may justly be considered as the invention of the art of printing."

Changes made: resampled from 22.05 kHz to 16 kHz and stored as 16-bit mono WAV.

## Derived audio

The files in `results/audio/` are derived from these clips (level scaling,
filtering through a synthetic echo path, mixing, added noise, and echo
cancellation). Material derived from the LibriSpeech clips is shared under the
same CC BY 4.0 licence.
