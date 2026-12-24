"""Score rally detection against the moments used in a finished reel.

    python -m tools.evaluate [LABELS.json]
"""
import json
import sys

import numpy as np

from highlights import rallies as R
from highlights.features import FPS, extract

labels = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/labels.json"))
names = sorted({s["source"] for s in labels})
data = {v: extract(f"data/videos/{v}.mp4") for v in names}
balls = {v: R.moving_balls(d["boxes"]) for v, d in data.items()}


def score(verbose=False):
    hit = kept = total = count = 0
    cov = []
    for v in names:
        d = data[v]
        T = int(d["frames"]) / FPS
        rs, _ = R.find_rallies(d["boxes"], T)
        total += T
        kept += sum(r["end"] - r["start"] for r in rs)
        count += len(rs)
        for s in (s for s in labels if s["source"] == v):
            c = max([0] + [min(r["end"], s["end"]) - max(r["start"], s["start"]) for r in rs]) / (s["end"] - s["start"])
            cov.append(c)
            if verbose and c < .9:
                print(f"  {v} {s['start']:.0f}-{s['end']:.0f} covered {c:.0%}")
        if verbose:
            print(v, f"head line {R.head_line(d['boxes']):.0f}", len(rs), "rallies:",
                  " ".join(f"{r['start']:.0f}-{r['end']:.0f}" for r in rs))
    cov = np.array(cov)
    return f"covered>=80%: {(cov >= .8).sum()}/{len(cov)}  >=50%: {(cov >= .5).sum()}  mean {cov.mean():.0%} | {count} rallies, keeps {kept / total:.0%} of video"


if __name__ == "__main__":
    orig = R.moving_balls
    R.moving_balls = lambda b: next(balls[v] for v in names if data[v]["boxes"] is b)
    for gap in (3, 4, 5, 6, 7):
        for hits in (3, 5):
            R.GAP, R.MIN_HITS = gap, hits
            print(gap, hits, score())
    R.GAP, R.MIN_HITS = 5.0, 2
    print(score(True))
