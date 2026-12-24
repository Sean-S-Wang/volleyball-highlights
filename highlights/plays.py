"""Recognise what any player does with the ball: attack, serve, block, dig or pass, set, or nothing.

A pretrained video model turns a short close-up of a player into numbers, and a small classifier
learns volleyball from the moments people have labelled. Only the small part is retrained.
"""
import json

import cv2
import numpy as np

from .features import BALL, FPS, HEIGHT, PERSON, WIDTH, graphics
from .players import _without_shoes
from .rallies import moving_balls

KINDS = ["none", "attack", "serve", "block", "dig", "set"]
FRAMES, SIZE, STEP = 32, 224, .05   # a close-up: 32 frames, 1.6 seconds
TALL = 85            # pixels; smaller people are too far away to judge
MOVES = 90           # at most this many moments per match found from movement alone


def key(mid, t, box):
    return f"{mid}@{t:.1f}@{(box[0] + box[2]) / 2:.0f}"


def _spread(found, wait=.8):
    """Keep the best of moments that are close together: rows of time, badness, box."""
    out = []
    found = sorted(found, key=lambda r: r[1])
    for r in found:
        if all(abs(r[0] - o[0]) > wait for o in out):
            out.append(r)
    return out


def by_ball(boxes, clips):
    """Moments when a moving ball comes within reach of somebody."""
    balls = _without_shoes(moving_balls(boxes), boxes)
    people = boxes[(boxes[:, 1] == PERSON) & (boxes[:, 6] - boxes[:, 4] > TALL)]
    found = []
    for a, b in clips:
        rally = []
        for t, x, y, size, _ in balls[(balls[:, 0] >= a) & (balls[:, 0] <= b)]:
            q = people[np.abs(people[:, 0] - t * FPS) < .6]
            if not len(q):
                continue
            h = q[:, 6] - q[:, 4]
            dx = np.maximum(np.abs(x - (q[:, 3] + q[:, 5]) / 2) / h - .12, 0)
            dy = np.maximum(np.maximum((q[:, 4] - y) / h - .12, (y - q[:, 4]) / h - .65), 0)
            far = np.where((size / h > .07) & (size / h < .24), np.hypot(dx, dy), 9)
            other = balls[(np.abs(balls[:, 0] - t) < .35) & (np.abs(balls[:, 0] - t) > .05)]
            moved = (np.hypot(other[:, 1] - x, other[:, 2] - y) > .6 * size) & (other[:, 3] > size * .5) & (other[:, 3] < size * 2)
            if far.min() < .3 and moved.any():
                rally.append((float(t), float(far.min()), *map(float, q[np.argmin(far), 3:7])))
        found += _spread(rally)
    return found


def by_movement(people, clips):
    """Jumps, crouches and oversized servers. The ball is often too blurred to see at a hit."""
    found = []
    for a, b in clips:
        p = people[(people[:, 0] >= a * FPS) & (people[:, 0] <= b * FPS) & (people[:, 4] - people[:, 2] > TALL * 1.2)]
        if len(p) < 5:
            continue
        rally = []
        t, h, x = p[:, 0] / FPS, p[:, 4] - p[:, 2], (p[:, 1] + p[:, 3]) / 2
        for i in range(len(p)):
            near = (np.abs(t - t[i]) < .85) & (np.abs(x - x[i]) < .5 * h[i]) & (h > .6 * h[i]) & (h < 1.7 * h[i])
            before, after = near & (t < t[i] - .3), near & (t > t[i] + .3)
            if not before.any() or not after.any() or p[i, 4] > HEIGHT - 8:
                continue
            rise = min(np.median(p[before, 4]), np.median(p[after, 4])) - p[i, 4]
            crouch = 1 - h[i] / np.percentile(h[near], 90)
            strength = max(rise / h[i] / .2, crouch / .35)
            if strength > 1:
                rally.append((float(t[i]), -float(strength), *map(float, p[i, 1:5])))
        first = p[t < a + 3]
        if len(first):
            big = first[np.argmax(first[:, 4] - first[:, 2])]
            if big[4] - big[2] > 1.35 * np.median(h):
                rally.append((float(big[0] / FPS), -9.0, *map(float, big[1:5])))
        found += _spread(rally, 1.2)
    return sorted(found, key=lambda r: r[1])[:MOVES]


def moments(boxes, people, clips, known=()):
    """Times and boxes worth a look; `known` labelled ones always stay in."""
    out = [(float(t), *map(float, box)) for t, box in known]
    for r in by_ball(boxes, clips) + by_movement(people, clips):
        t, box = r[0], r[2:]
        reach = .5 * (box[3] - box[1])
        if all(abs(t - o[0]) > .6 or abs((box[0] + box[2]) - (o[1] + o[3])) / 2 > reach for o in out):
            out.append((t, *box))
    # Rounded as in the labels file, so both give the same key.
    return np.array([(round(r[0], 2), *(round(v, 1) for v in r[1:])) for r in sorted(out)], np.float64).reshape(-1, 5)


def leaps(track, lost, clips):
    """Rows of time and box where a followed player is off the ground, or was briefly lost.

    `lost` marks the rows that filled a gap in the track: it is often a jump that loses a player.
    """
    t, feet, tall = track[:, 0] / FPS, track[:, 4], track[:, 4] - track[:, 2]
    out = []
    for i in range(len(t)):
        if any(a <= t[i] <= b for a, b in clips):
            up = np.percentile(feet[np.abs(t - t[i]) < 1.5], 60) - feet[i]
            if lost[i] or up > .06 * np.percentile(tall[np.abs(t - t[i]) < 2], 75):
                out.append((t[i], *track[i, 1:]))
    return np.array(out, np.float64).reshape(-1, 5)


def closeups(path, found):
    """Yield (index, frames) for each moment, reading the video once from front to back."""
    cap = cv2.VideoCapture(str(path))
    w, h, fps = cap.get(3), cap.get(4), cap.get(5)
    scale = min(WIDTH / w, HEIGHT / h)
    left, top = (WIDTH - w * scale) / 2, (HEIGHT - h * scale) / 2
    todo, live, n = list(range(len(found))), {}, None
    while todo or live:
        if not live:
            begin = max(0, int((found[todo[0], 0] - FRAMES / 2 * STEP) * fps) - 1)
            if n is None or begin > n + 2 * fps:
                cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
                n = begin
        while todo and (n + 1) / fps >= found[todo[0], 0] - FRAMES / 2 * STEP:
            i = todo.pop(0)
            t, x1, y1, x2, y2 = found[i]
            side = 1.9 * (y2 - y1) / scale
            cx, cy = ((x1 + x2) / 2 - left) / scale, ((y1 + y2) / 2 - .2 * (y2 - y1) - top) / scale
            z = SIZE / side
            live[i] = (np.float32([[z, 0, SIZE / 2 - cx * z], [0, z, SIZE / 2 - cy * z]]), [])
        ok = cap.grab()
        frame = None
        for i in list(live):
            view, frames = live[i]
            while len(frames) < FRAMES and (not ok or n / fps >= found[i, 0] + (len(frames) - FRAMES / 2) * STEP - .5 / fps):
                if ok and frame is None:
                    frame = cap.retrieve()[1]
                frames.append(cv2.warpAffine(frame, view, (SIZE, SIZE)) if ok
                              else frames[-1] if frames else np.zeros((SIZE, SIZE, 3), np.uint8))
            if len(frames) == FRAMES:
                yield i, np.stack(frames)
                del live[i]
        n += 1
    cap.release()


def describe(path, found, progress=None):
    """What the video model sees in each moment, as filmed and mirrored: (moments, 2, 1024)."""
    import torch
    from torchvision.models.video import Swin3D_B_Weights, swin3d_b
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half, memory = graphics()
    batch = 8 if memory > 10 else 2
    weights = Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1
    net = swin3d_b(weights=weights)
    net.head = torch.nn.Identity()
    net = net.eval().to(device)
    mean = torch.tensor(weights.transforms().mean, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(weights.transforms().std, device=device).view(1, 3, 1, 1, 1)
    out, held, done = np.zeros((len(found), 2, 1024), np.float32), [], 0

    def flush():
        x = torch.from_numpy(np.stack([f for _, f in held])[..., ::-1].copy()).to(device).permute(0, 4, 1, 2, 3).float() / 255
        x = (x - mean) / std
        with torch.inference_mode(), torch.autocast(device, enabled=half):
            for side, y in enumerate((x, x.flip(-1))):
                out[[i for i, _ in held], side] = net(y).flatten(1).float().cpu().numpy()
        held.clear()

    for item in closeups(path, found):
        held.append(item)
        done += 1
        if len(held) == batch:
            flush()
        if progress:
            progress(done / len(found))
    if held:
        flush()
    return out


def prepare(path, boxes, people, clips, cache, known=(), progress=None):
    found = moments(boxes, people, clips, known)
    seen = describe(path, found, progress)
    part = cache.with_suffix(".part.npz")
    np.savez(part, found=found, seen=seen.astype(np.float16))
    part.replace(cache)


def fit(seen, kinds):
    """Learn the small classifier. Rare plays count for more, so they are not drowned out."""
    import torch
    x = torch.tensor(np.concatenate([seen[:, 0], seen[:, 1]]), dtype=torch.float32)
    y = torch.tensor(np.r_[kinds, kinds], dtype=torch.long)
    mean, std = x.mean(0), x.std(0) + 1e-4
    x = (x - mean) / std
    w = torch.zeros(x.shape[1], len(KINDS), requires_grad=True)
    b = torch.zeros(len(KINDS), requires_grad=True)
    rare = (len(y) / len(KINDS) / torch.bincount(y, minlength=len(KINDS)).clamp(min=1)).sqrt()
    search = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        search.zero_grad()
        cost = torch.nn.functional.cross_entropy(x @ w + b, y, weight=rare) + .03 * (w ** 2).sum()
        cost.backward()
        return cost

    search.step(loss)
    return dict(mean=mean.numpy(), std=std.numpy(), w=w.detach().numpy(), b=b.detach().numpy())


def guess(model, seen):
    """Chance of each kind of play for each moment."""
    total = 0
    for side in (0, 1):
        z = (seen[:, side].astype(np.float32) - model["mean"]) / model["std"] @ model["w"] + model["b"]
        z = np.exp(z - z.max(1, keepdims=True))
        total = total + z / z.sum(1, keepdims=True) / 2
    return total


def score(seen, kinds, matches, steady):
    """How well it does on each match when it has only learned from the others, and what it said.

    `steady` marks the moments first sampled at random. The headline score uses only those: moments
    offered later are chosen by the model, so a score on them would move without it getting better.
    """
    held = np.zeros((len(kinds), len(KINDS)))
    for m in np.unique(matches):
        t = matches == m
        if t.all():
            return None, held
        held[t] = guess(fit(seen[~t], kinds[~t]), seen[t])
    said, played = held.argmax(1), kinds > 0
    test = played & steady if (played & steady).any() else played
    result = dict(plays=int(test.sum()), right=float((held[:, 1:].argmax(1) + 1 == kinds)[test].mean()) if test.any() else 0.0,
                  kinds={k: dict(total=int((kinds == i).sum()), found=int(((said == i) & (kinds == i)).sum()),
                                 said=int((said == i).sum())) for i, k in enumerate(KINDS)})
    return result, held


def queue(chances, limit=40):
    """Which unlabelled moments teach the most: likely examples of each play in turn, then toss-ups."""
    unsure = -(chances * np.log(chances + 1e-9)).sum(1)
    ranks = [np.argsort(-chances[:, KINDS.index(k)]) for k in ("block", "serve", "dig")]
    ranks += [np.argsort(-unsure), np.argsort(-chances[:, KINDS.index("attack")])]
    picked, at = [], [0] * len(ranks)
    while len(picked) < min(limit, len(chances)):
        for r, order in enumerate(ranks):
            while at[r] < len(order) and order[at[r]] in picked:
                at[r] += 1
            if at[r] < len(order) and len(picked) < limit:
                picked.append(int(order[at[r]]))
    return picked


def read_labels(file):
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
