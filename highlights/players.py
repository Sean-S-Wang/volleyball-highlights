"""Follow one player through a match from a click or two, and find when they play the ball."""
import cv2
import numpy as np

from .features import FPS, HEIGHT, PERSON, WIDTH, ahead, read_frames
from .rallies import moving_balls

STRIDE = 2         # look at people in every second analysed frame
MIN_HEIGHT = 70    # pixels; smaller people are on other courts
STRIPS = ((.18, .32), (.32, .48), (.52, .66), (.68, .85))  # chest, waist, shorts, legs


def _colours(frame, box):
    """Typical colour of four body strips, with lightness counting less than hue."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    left, right = int(max(0, x1 + .25 * w)), int(min(WIDTH, x2 - .25 * w))
    out = []
    for a, b in STRIPS:
        patch = frame[int(max(0, y1 + a * h)):int(min(HEIGHT, y1 + b * h)), left:right]
        if patch.size < 12:
            return None
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        out += list(np.median(lab, 0) * (.5, 1.5, 1.5))
    return out


class Looks:
    """Collects what everybody looks like, one frame at a time."""

    def __init__(self):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(self.device)
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)
        self.people, self.colours, self.deep, self.crops = [], [], [], []

    def _flush(self):
        if self.crops:
            x = np.stack(self.crops)[..., ::-1].copy()
            x = self.torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255
            with self.torch.inference_mode():
                self.deep.append(self.net((x - self.mean) / self.std).cpu().numpy())
            self.crops.clear()

    def see(self, i, frame, rows):
        """Look at the people in frame i, given its rows from features.detect."""
        if i % STRIDE:
            return
        for box in rows[(rows[:, 1] == PERSON) & (rows[:, 2] >= .4) & (rows[:, 6] - rows[:, 4] >= MIN_HEIGHT), 3:7]:
            c = _colours(frame, box)
            if c is None:
                continue
            x1, y1, x2, y2 = box.astype(int)
            self.crops.append(cv2.resize(frame[max(0, y1):y2, max(0, x1):x2], (96, 192)))
            self.people.append((i, *box))
            self.colours.append(c)
        if len(self.crops) >= 256:
            self._flush()

    def save(self, cache):
        """People seen in the match (frame, box) and what each one looks like."""
        self._flush()
        if not self.people:
            return np.zeros((0, 5), np.float32), np.zeros((0, 1), np.float32)
        colours, deep = np.array(self.colours, np.float32), np.concatenate(self.deep)
        deep -= deep.mean(0)
        _, vectors = np.linalg.eigh(deep.T @ deep)
        deep = deep @ vectors[:, -48:]
        # Each half is scaled to the same overall spread, so neither drowns out the other.
        half = [(a - a.mean(0)) / np.sqrt(a.var(0).sum() + 1e-6) for a in (colours, deep)]
        people, looks = np.array(self.people, np.float32), np.hstack(half).astype(np.float32)
        part = cache.with_suffix(".part.npz")
        np.savez(part, people=people, looks=looks)
        part.replace(cache)
        return people, looks


def describe(path, boxes, cache, progress=None):
    """The people in a match whose boxes are already known. Cached."""
    if cache.exists():
        with np.load(cache) as z:
            return z["people"], z["looks"]
    seen = Looks()
    edges = np.searchsorted(boxes[:, 0], np.arange(boxes[-1, 0] + 2)) if len(boxes) else [0]
    for i, frame in enumerate(ahead(read_frames(path))):
        if i + 1 < len(edges):
            seen.see(i, frame, boxes[edges[i]:edges[i + 1]])
        if progress and i % 50 == 0:
            progress(i)
    return seen.save(cache)


def person_at(people, t, x, y):
    """Index of the person under a click at time t, in analysed-frame pixels, or None."""
    near = np.flatnonzero(np.abs(people[:, 0] - t * FPS) <= STRIDE * 2)
    p = people[near]
    inside = near[(p[:, 1] <= x) & (x <= p[:, 3]) & (p[:, 2] <= y) & (y <= p[:, 4])]
    if not len(inside):
        return None
    p = people[inside]
    # Closest in time first; when boxes overlap, the person standing in front (lowest feet).
    return int(inside[np.lexsort((-p[:, 4], np.abs(p[:, 0] - t * FPS)))[0]])


def follow(people, looks, picks):
    """Indices of the rows of people that show the picked player."""
    from scipy.spatial.distance import cdist
    frames = people[:, 0].astype(int)

    def best_per_frame(score):
        ranked = np.lexsort((-score, frames))
        return ranked[np.flatnonzero(np.r_[True, np.diff(frames[ranked]) > 0])]

    d = cdist(looks, looks[picks]).min(1)
    rivals = np.setdiff1d(np.flatnonzero(np.isin(frames, frames[picks])), picks)
    score = -d
    for _ in range(4):
        # Learn this player against everyone seen at the same moments, who cannot be them.
        best = best_per_frame(score)
        sure = np.union1d(best[np.argsort(-score[best])[:max(60, len(best) // 4)]], picks)
        others = np.setdiff1d(np.flatnonzero(np.isin(frames, frames[sure])), sure)
        others = np.union1d(others, rivals)
        score = _classify(looks, sure, others)
    best = best_per_frame(score)
    return best[score[best] > 0]


GAP = 1.5  # seconds a player can be lost for and still be picked up again
CARRY = 1.0  # seconds to keep after a player who is not picked up again


def _carry(people, last, step):
    """Follow somebody from box to box, forwards or backwards in time, while it is clear who they are."""
    out, f = [], last[0]
    while abs(f + step - last[0]) <= CARRY * FPS:
        f += step
        p = people[np.searchsorted(people[:, 0], f):np.searchsorted(people[:, 0], f, side="right")]
        now = out[-1] if out else last
        tall, h = now[4] - now[2], p[:, 4] - p[:, 2]
        off = np.hypot((p[:, 1] + p[:, 3] - now[1] - now[3]) / 2, p[:, 4] - now[4]) / tall + .5 * np.abs(h / tall - 1)
        ranked = np.argsort(off)
        # Stop as soon as a second person would do nearly as well.
        if not len(p) or off[ranked[0]] > .45 or (len(p) > 1 and off[ranked[1]] < off[ranked[0]] + .15):
            break
        out.append(p[ranked[0]])
    return out


def bridge(people, track):
    """Fill short gaps in a player's track, mostly jumps, where their clothes look different.

    Both are rows of frame and box. Somebody standing about where the player must be, at about
    the right size, is taken to be them. In longer gaps they are followed for a second from each
    end. Only for showing them and naming their plays: `suggest`
    was tuned on the track without this.
    """
    track = track[np.argsort(track[:, 0])]
    found = []
    for a, b in zip(track[:-1], track[1:]):
        if b[0] - a[0] > GAP * FPS:
            on = _carry(people, a, STRIDE)
            back = _carry(people, b, -STRIDE)
            found += on + [r for r in back if not on or r[0] > on[-1][0]]
            continue
        if b[0] - a[0] <= STRIDE:
            continue
        for f in np.arange(a[0] + 1, b[0]):
            p = people[np.searchsorted(people[:, 0], f):np.searchsorted(people[:, 0], f, side="right")]
            if not len(p):
                continue
            want = a + (b - a) * (f - a[0]) / (b[0] - a[0])
            tall, h = want[4] - want[2], p[:, 4] - p[:, 2]
            aside = np.abs((p[:, 1] + p[:, 3]) / 2 - (want[1] + want[3]) / 2) / tall
            up = (want[4] - p[:, 4]) / tall
            fits = (aside < .5) & (up > -.25) & (up < .7) & (h > .65 * tall) & (h < 1.5 * tall)
            if fits.any():
                found.append(p[np.argmin(np.where(fits, aside + .3 * np.abs(up) + .5 * np.abs(h / tall - 1), 9))])
    if not found:
        return track
    out = np.vstack([track, found])
    return out[np.argsort(out[:, 0], kind="stable")]


def _classify(x, yes, no, reg=.02):
    """Regularised least-squares classifier; positive scores mean yes."""
    x = np.hstack([x, (x ** 2)[:, :12], np.ones((len(x), 1), x.dtype)])
    a, y = np.vstack([x[yes], x[no]]), np.r_[np.ones(len(yes)), -np.ones(len(no))]
    w = np.r_[np.full(len(yes), .5 / len(yes)), np.full(len(no), .5 / max(1, len(no)))]
    aw = a * w[:, None]
    return x @ np.linalg.solve(aw.T @ a + reg * np.eye(a.shape[1]) * np.trace(aw.T @ a) / a.shape[1], aw.T @ y)


def _without_shoes(balls, boxes):
    """Drop balls on somebody's legs: shoes and knee pads are often mistaken for one."""
    p = boxes[boxes[:, 1] == PERSON]
    keep = np.ones(len(balls), bool)
    first = np.searchsorted(p[:, 0], np.round(balls[:, 0] * FPS))
    last = np.searchsorted(p[:, 0], np.round(balls[:, 0] * FPS), side="right")
    for i, (_, x, y, size, _) in enumerate(balls):
        q = p[first[i]:last[i]]
        h, slack = q[:, 6] - q[:, 4], size / 2
        keep[i] = not ((x > q[:, 3] - slack) & (x < q[:, 5] + slack) & (y > q[:, 4] + .62 * h) & (y < q[:, 6] + slack)).any()
    return balls[keep]


def touches(people, mine, boxes, balls=None):
    """Times when the ball reaches the player at about the right size to be at their distance."""
    balls = _without_shoes(moving_balls(boxes) if balls is None else balls, boxes)
    times, spots = [], []
    for f, x1, y1, x2, y2 in people[np.sort(mine)]:
        near = balls[np.abs(balls[:, 0] * FPS - f) <= 1.01]
        h, x = y2 - y1, (x1 + x2) / 2
        ratio = near[:, 3] / h
        hit = ((np.abs(near[:, 1] - x) < .38 * h) & (near[:, 2] > y1 - .35 * h)
               & (near[:, 2] < y1 + .65 * h) & (ratio > .07) & (ratio < .22))
        for t, bx, by, size, _ in near[hit]:
            # A ball in play moves; a hat or a badge on the player stays put.
            other = balls[(np.abs(balls[:, 0] - t) < .25) & (np.abs(balls[:, 0] - t) > .05)]
            gap = np.hypot(other[:, 1] - bx, other[:, 2] - by) / h
            alike = (other[:, 3] > size * .5) & (other[:, 3] < size * 2)
            if ((gap > .15) & (gap < 2.5) & alike).any():
                times.append(t)
                spots.append(((bx - x) / h, (by - y1) / h))
    if not times:
        return []
    times, spots = np.array(times), np.array(spots)
    # Something worn turns up at the same place on the body again and again.
    crowd = (np.abs(spots[:, None] - spots[None]).max(2) < .05).sum(1)
    times = np.unique(np.round(times[crowd <= max(6, .12 * len(times))], 1))
    if not len(times):
        return []
    return [float(g[0]) for g in np.split(times, np.flatnonzero(np.diff(times) > .8) + 1)]


def _near_side(people, start, seconds):
    """Per sampled frame at the start of a rally: the three people closest to the camera."""
    opening = people[(people[:, 0] >= start * FPS) & (people[:, 0] < (start + seconds) * FPS)]
    for f in np.unique(opening[:, 0]):
        p = opening[opening[:, 0] == f]
        yield p[np.argsort(-p[:, 4])[:3]]


def we_serve(people, starts):
    """For each rally start, whether the team nearest the camera serves.

    A team waiting to receive crouches with feet wide apart; a serving team stands upright,
    and its server is often right in front of the camera.
    """
    wide, big = [], []
    for start in starts:
        w, b = [0.], [1.]
        for p in _near_side(people, start, 1.7):
            h = p[:, 4] - p[:, 2]
            w.append(float(np.mean((p[:, 3] - p[:, 1]) / h)))
            b.append(float(h.max() / np.median(h)))
        wide.append(np.median(w[1:] or w))
        big.append(np.median(b[1:] or b))
    wide, big = np.array(wide), np.array(big)
    if len(wide) < 8:
        return wide < .5
    s = np.sort(wide)
    split = max(range(3, len(s) - 3), key=lambda i: i * (len(s) - i) * (s[i:].mean() - s[:i].mean()) ** 2)
    return (wide < (s[split - 1] + s[split]) / 2) | (big > 1.4)


def serves(people, mine, starts, ours):
    """For each rally start, whether the followed player is the one serving."""
    me = people[np.sort(mine)]
    if not len(me):
        return np.zeros(len(starts), bool)
    out = []
    for start, near in zip(starts, ours):
        t = me[:, 0] / FPS - start
        # Compare with nearby minutes only: people look bigger from one end of a gym than the other.
        around = me[(np.abs(t) < 60) & (np.abs(t) > 5)]
        first, soon = me[(t >= 0) & (t < .8)], me[(t >= 0) & (t < 4)]
        if not near or not len(soon) or len(around) < 20:
            out.append(False)
            continue
        large = 1.25 * np.median(around[:, 4] - around[:, 2])
        # The server starts behind or beside the camera: out of shot, or much larger than usual.
        hidden = len(first) <= 1 and (soon[:3, 4] - soon[:3, 2]).max() > .9 * large
        out.append(bool(hidden or (len(first) and np.median(first[:, 4] - first[:, 2]) > large)))
    return np.array(out)


def _near_camera(people, mine, clips):
    """For each clip, whether the player is on the camera's side of the net.

    Judged from how low in the picture their feet get over the surrounding two minutes. A setter
    stays at the net but comes back for huddles, while the far team never crosses the net.
    """
    frames, first = np.unique(people[:, 0], return_index=True)
    order = np.lexsort((-people[:, 4], people[:, 0]))
    feet = people[order, 4]
    count = np.diff(np.r_[first, len(people)])
    full = count >= 7
    close = np.array([np.median(feet[a:a + 3]) for a in first[full]])
    distant = np.array([feet[a + 5] for a in first[full]])
    out = []
    for a, b in clips:
        middle = (a + b) / 2 * FPS
        me = people[mine][np.abs(people[mine, 0] - middle) < 60 * FPS]
        near = np.abs(frames[full] - middle) < 60 * FPS
        if not len(me) or not near.any():
            out.append(True)
            continue
        net, back = np.median(distant[near]), np.median(close[near])
        usual, deepest = (np.percentile(me[:, 4], (50, 95)) - net) / max(1, back - net)
        out.append(usual > .3 and deepest > .75)
    return np.array(out)


LOW = .3  # a dig: the player's box this much shorter than when they stand


def digs(people, mine, touched):
    """The touches made while the player was down low."""
    me = people[np.sort(mine)]
    t, tall = me[:, 0] / FPS, me[:, 4] - me[:, 2]
    out = []
    for hit in touched:
        for i in np.flatnonzero(np.abs(t - hit) < .6):
            # A player cut off by the bottom of the picture only looks short.
            whole = me[i, 4] < 712 and (t < t[i] - .25).any() and (t > t[i] + .25).any()
            if whole and 1 - tall[i] / np.percentile(tall[np.abs(t - t[i]) <= 3], 75) > LOW:
                out.append(hit)
                break
    return out


def tosses(clips, ours):
    """For each clip, whether the ball was only tossed back for the next serve.

    Nobody crouches for a toss, so it looks like our serve. But it is over in one short flight and
    the real serve follows within seconds, while after a rally the ball has to be fetched first.
    """
    gaps = np.array([b[0] - a[1] for a, b in zip(clips, clips[1:])])
    if not len(gaps) or np.median(gaps) < 1:  # Already cut into rallies: the gaps say nothing.
        return np.zeros(len(clips), bool)
    short = np.array([b - a <= 7 for a, b in clips])  # 2 s in the air, plus the 5 s clips add around it
    return short & np.r_[gaps <= 7, False] & ours


def suggest(people, clips, mine=None, touched=()):
    """Indices of clips worth keeping: the player served or touched the ball and their team won.

    A low dig counts whoever won, because a great save is worth seeing in a lost rally too.

    Without a player, every rally won by the team on the camera's side. The winner of a rally
    serves the next one, so the winner of the last clip is never known. Tosses are left out.
    """
    ours = we_serve(people, [a for a, _ in clips])
    real = np.flatnonzero(~tosses(clips, ours))
    clips, ours = [clips[i] for i in real], ours[real]
    starts = [a for a, _ in clips]
    if mine is None:
        return [int(real[i]) for i in range(len(clips) - 1) if ours[i + 1]]
    near = _near_camera(people, mine, clips)
    served = serves(people, mine, starts, ours & near)
    saves = digs(people, mine, touched)
    out = []
    for i, (a, b) in enumerate(clips):
        involved = served[i] or any(a <= t <= b for t in touched)
        won = i + 1 < len(clips) and ours[i + 1] == near[i]
        if (involved and won) or any(a <= t <= b for t in saves):
            out.append(int(real[i]))
    return out
