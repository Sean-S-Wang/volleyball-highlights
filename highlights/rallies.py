"""Split a match into rallies: stretches where a moving ball keeps going above head height."""
import numpy as np

from .features import BALL, FPS, PERSON

GAP = 5.0        # seconds without a high ball that ends a rally
PAD_BEFORE = 2.0
PAD_AFTER = 3.0
MIN_HITS = 2     # high-ball detections needed to call it a rally; aces show only a few


CUT_JUMP = 2.5          # how far a frame's change must exceed its neighbours' to be a cut
CUTS_PER_MINUTE = 4     # more than this means somebody already edited the video into rallies


def find_cuts(change):
    """Times where one shot jumps to the next."""
    around = np.array([np.median(np.r_[change[max(0, i - 6):i], change[i + 1:i + 7], 0]) for i in range(len(change))])
    jump = change / (around + .3)
    peak = np.array([jump[max(0, i - 5):i + 6].max() for i in range(len(jump))])
    return np.flatnonzero((jump > CUT_JUMP) & (jump == peak)) / FPS


def find_clips(boxes, change, duration):
    """Clips to review: the shots of an already edited video, otherwise the detected rallies."""
    cuts = find_cuts(change)
    if len(cuts) > CUTS_PER_MINUTE * duration / 60:
        edges = [0.0, *cuts, duration]
        shots = [(a, b - .1) for a, b in zip(edges, edges[1:]) if b - a >= 2]
        return [(float(a), float(b)) for a, b in shots]
    return [(r["start"], r["end"]) for r in find_rallies(boxes, duration)[0]]


def moving_balls(boxes):
    """Ball detections as columns t, x, y, size, conf, without lamps, logos and parked balls."""
    b = boxes[boxes[:, 1] == BALL]
    t = b[:, 0] / FPS
    x, y = (b[:, 3] + b[:, 5]) / 2, (b[:, 4] + b[:, 6]) / 2
    size = np.maximum(b[:, 5] - b[:, 3], b[:, 6] - b[:, 4])
    keep = np.ones(len(b), bool)
    for i in range(len(b)):
        near = (np.abs(x - x[i]) < 5) & (np.abs(y - y[i]) < 5)
        # Fixed objects recur in one spot, either for seconds or across the whole match.
        keep[i] = (near & (np.abs(t - t[i]) < 3)).sum() <= 5 and near.sum() <= 25
    return np.column_stack([t, x, y, size, b[:, 2]])[keep]


def head_line(boxes):
    """Height in the frame that heads rarely reach; a ball above it is in flight."""
    tops = boxes[boxes[:, 1] == PERSON][:, 4]
    return float(np.median(tops)) - 35 if len(tops) else 300.0


def find_rallies(boxes, duration):
    balls = moving_balls(boxes)
    high = balls[balls[:, 2] < head_line(boxes)]
    if not len(high):
        return [], balls
    rallies = []
    for group in np.split(high, np.flatnonzero(np.diff(high[:, 0]) > GAP) + 1):
        if len(np.unique(group[:, 0])) < MIN_HITS:
            continue
        rallies.append(dict(start=float(max(0, group[0, 0] - PAD_BEFORE)),
                            end=float(min(duration, group[-1, 0] + PAD_AFTER)),
                            first=float(group[0, 0]), last=float(group[-1, 0]), hits=len(group)))
    return rallies, balls
