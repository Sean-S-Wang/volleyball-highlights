"""Find which moments of the source videos were used in a finished highlight reel.

Audio is compared with normalised cross-correlation: each short window of the
reel is searched for in every source. Consecutive windows that agree on the same
source and time offset are joined into one segment. The result is the "answer
key" used to measure highlight detection.

    python tools/match_reel.py REEL.mp4 SOURCE.mp4 [SOURCE.mp4 ...] -o data/labels.json
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfilt

RATE = 8000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_audio(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    # Drop rumble, which correlates with everything.
    return sosfilt(butter(4, 200, "highpass", fs=RATE, output="sos"), audio)


class Source:
    """Source audio with its spectrum precomputed, so each search is one inverse FFT."""

    def __init__(self, audio, n):
        self.n, self.valid = n, len(audio) - n + 1
        self.size = 2 ** int(np.ceil(np.log2(len(audio) + n)))
        self.spectrum = torch.fft.rfft(torch.tensor(audio, dtype=torch.float32, device=DEVICE), self.size)
        total = np.concatenate([[0.0], np.cumsum(audio ** 2)])
        energy = np.maximum(total[n:] - total[:-n], 1e-6)
        self.norm = torch.tensor(np.sqrt(energy), dtype=torch.float32, device=DEVICE)

    def best_match(self, window):
        """Return (score 0..1, start second) of the best position of window."""
        w = torch.tensor(window, dtype=torch.float32, device=DEVICE)
        corr = torch.fft.irfft(self.spectrum * torch.fft.rfft(w, self.size).conj(), self.size)
        score = corr[:self.valid] / (self.norm * w.norm() + 1e-9)
        i = int(score.argmax())
        return float(score[i]), i / RATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reel", type=Path)
    ap.add_argument("sources", type=Path, nargs="+")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=0.5)
    args = ap.parse_args()

    reel = load_audio(args.reel)
    n, hop = int(args.window * RATE), int(args.hop * RATE)
    sources = {p.stem: Source(load_audio(p), n) for p in args.sources}

    hits, scores = [], []
    for i in range(0, len(reel) - n, hop):
        window = reel[i:i + n]
        score, at, name = max((*src.best_match(window), key) for key, src in sources.items())
        scores.append(score)
        if score >= args.min_score:
            hits.append((i / RATE, name, at, score))

    segments = []
    for t, name, at, score in hits:
        last = segments[-1] if segments else None
        if (last and last["source"] == name and t - last["reel_end"] <= 1.0
                and abs((at - t) - last["offset"]) < 0.1):
            last["reel_end"], last["end"] = t + args.window, at + args.window
            last["scores"].append(score)
        else:
            segments.append(dict(source=name, start=at, end=at + args.window, reel_start=t,
                                 reel_end=t + args.window, offset=at - t, scores=[score]))
    # One window on its own is not enough evidence.
    segments = [s for s in segments if len(s["scores"]) >= 2]
    for s in segments:
        s["score"] = float(np.mean(s.pop("scores")))
        del s["offset"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(segments, indent=1))
    print("score histogram (0..1, tenths):", np.histogram(scores, 10, (0, 1))[0].tolist())
    print(f"reel {len(reel) / RATE:.0f}s, matched {sum(s['end'] - s['start'] for s in segments):.0f}s")
    for s in segments:
        print(f"{s['source']} {s['start']:7.1f}-{s['end']:7.1f}  reel {s['reel_start']:6.1f}  score {s['score']:.2f}")


if __name__ == "__main__":
    main()
