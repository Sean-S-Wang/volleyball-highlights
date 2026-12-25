"""Local web app: paste a video, review the rallies, export the reel.

    python -m highlights.app
"""
import json
import os
import re
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import features, players, plays, rallies, video

# yt-dlp looks for its JavaScript runtime on PATH; ours is installed next to python.exe.
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]

MATCHES = features.ROOT / "data" / "matches"
TRACKS = features.ROOT / "data" / "tracks"
PLAYS = features.ROOT / "data" / "plays.json"  # what people said happened, by moment
MODEL = features.ROOT / "data" / "plays-model.npz"
# A copy given to someone else has the trained model but not the labels behind it, so
# retraining there would replace it with a far worse one.
TEACHABLE = "HIGHLIGHTS_SHARED" not in os.environ
PORT = int(os.environ.get("PORT", 8765))
app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
job = dict(state="idle", step="", progress=0.0, error="", match=None, output=None)
lock = threading.Lock()
edits = threading.Lock()  # held while a match file is read, changed and written back


class Source(BaseModel):
    source: str


class Clip(BaseModel):
    start: float
    end: float
    pick: Literal["", "keep", "skip"] = ""
    tag: Literal["", "kill", "ace", "block", "dig", "rally"] = ""  # why it was kept
    auto: bool = False  # picked by the app and not yet confirmed by the viewer


class Reel(BaseModel):
    matches: list[str]
    name: str = ""


class Clips(BaseModel):
    clips: list[Clip]


class Mark(BaseModel):
    """A click on a player: time in seconds, position in the analysed 1280x720 frame."""
    t: float
    x: float
    y: float
    name: str = ""
    player: int | None = None  # an existing player, when correcting who is followed


class Play(BaseModel):
    id: str
    kind: Literal["", "none", "attack", "serve", "block", "dig", "set", "unsure"]  # "" takes a label back


def match_file(mid):
    if not re.fullmatch(r"[\w-]+", mid):
        raise HTTPException(404)
    return MATCHES / f"{mid}.json"


def people_file(mid):
    return video.VIDEOS / f"{mid}.people.npz"


def track_file(mid, pid):
    return TRACKS / f"{mid}.{pid}.json"


def leaps_file(mid, pid):
    return video.VIDEOS / f"{mid}.{pid}.leaps.npz"


def load(mid):
    f = match_file(mid)
    if not f.exists():
        raise HTTPException(404, "No such match")
    return json.loads(f.read_text(encoding="utf-8"))


def save(match):
    MATCHES.mkdir(parents=True, exist_ok=True)
    write(match_file(match["id"]), match)


def write(f, data):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(f)
            return
        except PermissionError:  # Windows refuses while a backup or virus scan has the file open.
            if attempt == 19:
                raise
            time.sleep(.1)


def start(work):
    """Run one job at a time in the background, reporting through `job`."""
    with lock:
        if job["state"] == "running":
            raise HTTPException(409, "Something is already running")
        job.update(state="running", step="Starting", progress=0.0, error="", match=None, output=None)

    def run():
        try:
            work()
            job["state"] = "done"
        except Exception as e:
            job.update(state="error", error=re.sub(r"\x1b\[[0-9;]*m", "", str(e))[:500])

    threading.Thread(target=run, daemon=True).start()


def step(name):
    job.update(step=name, progress=0.0)
    return lambda p: job.update(progress=min(1.0, p))


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/about")
def about():
    return dict(teachable=TEACHABLE)


@app.get("/api/job")
def get_job():
    return job


@app.get("/api/matches")
def matches():
    files = sorted(MATCHES.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    found = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return [dict(id=m["id"], title=m["title"], clips=len(m["clips"]),
                 reviewed=sum(c["pick"] != "" for c in m["clips"]),
                 kept=sum(c["pick"] == "keep" for c in m["clips"]),
                 seconds=sum(c["end"] - c["start"] for c in m["clips"] if c["pick"] == "keep")) for m in found]


@app.post("/api/analyze")
def analyze(body: Source):
    def work():
        mid, title, path = video.fetch(body.source, step("Downloading"))
        if match_file(mid).exists():  # Never throw away an earlier review.
            job["match"] = mid
            return
        info = video.probe(path)
        progress = step("Finding the ball and players")
        total = info["duration"] * features.FPS
        cache = video.VIDEOS / f"{mid}.features.npz"
        looks = None if cache.exists() or people_file(mid).exists() else players.Looks()
        data = features.extract(path, lambda n: progress(n / total), cache, info["audio"], looks and looks.see)
        if looks:
            looks.save(people_file(mid))
        found = rallies.find_clips(data["boxes"], data["change"], info["duration"])
        if not people_file(mid).exists():
            progress = step("Learning what each player looks like")
            players.describe(path, data["boxes"], people_file(mid), lambda n: progress(n / total))
        step("Preparing the video for review")
        preview = video.browser_copy(mid, path, info)
        save(dict(id=mid, title=title, path=str(path), preview=str(preview), duration=info["duration"],
                  audio=info["audio"], players=[],
                  clips=[dict(start=round(a, 2), end=round(b, 2), pick="") for a, b in found]))
        job["match"] = mid

    start(work)
    return job


@app.get("/api/matches/{mid}")
def get_match(mid: str):
    m = load(mid)
    return {**{k: m[k] for k in ("id", "title", "duration", "clips")}, "players": m.get("players", [])}


@app.post("/api/matches/{mid}/players")
def follow_player(mid: str, mark: Mark):
    """Follow whoever was clicked, or improve an existing player with another click."""
    m = load(mid)
    data = features.extract(m["path"], cache=video.VIDEOS / f"{mid}.features.npz", has_audio=m["audio"])
    people, looks = players.describe(m["path"], data["boxes"], people_file(mid))
    if players.person_at(people, mark.t, mark.x, mark.y) is None:
        raise HTTPException(422, "Nobody was recognised there. Try a moment where the player stands clear of others.")
    with edits:
        m = load(mid)
        known = m.setdefault("players", [])
        if mark.player is None:
            who = dict(id=max([0] + [p["id"] for p in known]) + 1, name="", marks=[])
            who["name"] = mark.name.strip()[:40] or f"Player {who['id']}"
            known.append(who)
        else:
            who = next((p for p in known if p["id"] == mark.player), None)
            if who is None:
                raise HTTPException(404, "No such player")
        who["marks"].append([mark.t, mark.x, mark.y])
        picks = sorted({players.person_at(people, *k) for k in who["marks"]})
        mine = players.follow(people, looks, np.array(picks))
        who["touches"] = players.touches(people, mine, data["boxes"])
        track = [[round(float(r[0]) / features.FPS, 1), *(int(v) for v in r[1:])] for r in people[np.sort(mine)]]
        TRACKS.mkdir(parents=True, exist_ok=True)
        track_file(mid, who["id"]).write_text(json.dumps(track))
        save(m)
    return who


@app.get("/api/matches/{mid}/suggest")
def suggest(mid: str, player: int | None = None):
    """Clips the followed player's team won with them involved plus their low digs, or all those the near team won."""
    m = load(mid)
    data = features.extract(m["path"], cache=video.VIDEOS / f"{mid}.features.npz", has_audio=m["audio"])
    people, looks = players.describe(m["path"], data["boxes"], people_file(mid))
    clips = [(c["start"], c["end"]) for c in m["clips"]]
    if player is None:
        return dict(clips=players.suggest(people, clips))
    who = find_player(m, player)
    picks = sorted({players.person_at(people, *k) for k in who["marks"]})
    mine = players.follow(people, looks, np.array(picks))
    return dict(clips=players.suggest(people, clips, mine, players.touches(people, mine, data["boxes"])))


def whole_track(mid, pid):
    """The player's track with short gaps filled, and which rows filled them."""
    match_file(mid)
    if not track_file(mid, pid).exists():
        raise HTTPException(404, "No such player")
    track = np.array(json.loads(track_file(mid, pid).read_text()), np.float64).reshape(-1, 5)
    track[:, 0] = np.round(track[:, 0] * features.FPS)
    with np.load(people_file(mid)) as z:
        whole = players.bridge(z["people"].astype(np.float64), track)
    return whole, ~np.isin(whole[:, 0], track[:, 0])


@app.get("/api/matches/{mid}/players/{pid}/track")
def get_track(mid: str, pid: int):
    return [[round(r[0] / features.FPS, 1), *(int(v) for v in r[1:])] for r in whole_track(mid, pid)[0].tolist()]


def find_player(m, pid):
    who = next((p for p in m.get("players", []) if p["id"] == pid), None)
    if who is None:
        raise HTTPException(404, "No such player")
    return who


@app.get("/api/matches/{mid}/players/{pid}/bets")
def get_bets(mid: str, pid: int):
    """For each clip, how likely the player attacks in it, and whether auto-select would choose it.

    `able` is false when there is no trained model, `ready` when their jumps are still to be watched.
    """
    m = load(mid)
    who, file = find_player(m, pid), leaps_file(mid, pid)
    if not MODEL.exists():
        return dict(able=False, ready=False, bets=[])
    if not file.exists():
        return dict(able=True, ready=False, bets=[])
    with np.load(file) as z:
        if json.loads(str(z["marks"])) != who["marks"]:  # The player has been corrected since.
            return dict(able=True, ready=False, bets=[])
        found, seen = z["found"], z["seen"]
    with np.load(MODEL) as z:
        model = {k: z[k] for k in ("mean", "std", "w", "b")}
    attack = plays.guess(model, seen)[:, plays.KINDS.index("attack")] if len(seen) else np.zeros(0)
    chosen = set(suggest(mid, pid)["clips"])
    bets = []
    for i, c in enumerate(m["clips"]):
        here = attack[(found[:, 0] >= c["start"]) & (found[:, 0] <= c["end"])]
        bets.append(dict(attack=round(float(here.max()), 3) if len(here) else 0.0, chosen=i in chosen))
    return dict(able=True, ready=True, bets=bets)


@app.post("/api/matches/{mid}/players/{pid}/bets")
def find_bets(mid: str, pid: int):
    """Watch the player's jumps, which `get_bets` needs. Takes a minute or two, once per player."""
    m = load(mid)
    who = find_player(m, pid)

    def work():
        progress = step(f"Watching {who['name']}'s jumps")
        found = plays.leaps(*whole_track(mid, pid), [(c["start"], c["end"]) for c in m["clips"]])
        seen = plays.describe(m["path"], found, progress) if len(found) else np.zeros((0, 2, 1024))
        part = leaps_file(mid, pid).with_suffix(".part.npz")
        np.savez(part, found=found, seen=seen.astype(np.float16), marks=json.dumps(who["marks"]))
        part.replace(leaps_file(mid, pid))

    start(work)
    return job


@app.delete("/api/matches/{mid}/players/{pid}")
def forget_player(mid: str, pid: int):
    with edits:
        m = load(mid)
        m["players"] = [p for p in m.get("players", []) if p["id"] != pid]
        save(m)
        track_file(mid, pid).unlink(missing_ok=True)
        leaps_file(mid, pid).unlink(missing_ok=True)
    return dict(ok=True)


@app.put("/api/matches/{mid}/clips")
def put_clips(mid: str, body: Clips):
    with edits:
        m = load(mid)
        if any(not 0 <= c.start < c.end <= m["duration"] + 0.5 for c in body.clips):
            raise HTTPException(422, "A clip is outside the video")
        m["clips"] = [c.model_dump() for c in body.clips]
        save(m)
    return dict(ok=True)


def plays_file(mid):
    return video.VIDEOS / f"{mid}.plays.npz"


def seen_plays():
    """Every prepared moment: keys, matches, times with boxes, and what the video model saw."""
    keys, mids, found, seen = [], [], [], []
    for f in sorted(MATCHES.glob("*.json")):
        if plays_file(f.stem).exists():
            with np.load(plays_file(f.stem)) as z:
                found.append(z["found"])
                seen.append(z["seen"])
            keys += [plays.key(f.stem, r[0], r[1:]) for r in found[-1]]
            mids += [f.stem] * len(found[-1])
    if not keys:
        return [], np.array([]), np.zeros((0, 5)), np.zeros((0, 2, 1024))
    return keys, np.array(mids), np.concatenate(found), np.concatenate(seen)


def known_plays(keys, labels):
    """Positions of the moments with a usable label, and those labels as numbers."""
    at = [i for i, k in enumerate(keys) if labels.get(k, {}).get("kind") in plays.KINDS]
    return np.array(at, int), np.array([plays.KINDS.index(labels[keys[i]]["kind"]) for i in at], int)


@app.get("/api/plays")
def get_plays():
    """Labelling progress, how good the model is, and the next moments to label."""
    labels = plays.read_labels(PLAYS)
    titles = {f.stem: json.loads(f.read_text(encoding="utf-8"))["title"] for f in MATCHES.glob("*.json")}
    out = dict(counts={k: sum(v["kind"] == k for v in labels.values()) for k in plays.KINDS},
               yours=sum(v["by"] == "you" and v["kind"] != "unsure" for v in labels.values()), fresh=0,
               missing=[t for m, t in titles.items() if not plays_file(m).exists()], score=None, before=None, queue=[])
    if not MODEL.exists():
        return out
    with np.load(MODEL) as z:
        model = {k: z[k] for k in ("mean", "std", "w", "b")}
        info = json.loads(str(z["info"]))
    out.update(score=info["score"], before=info["before"],
               fresh=sum(info["labels"].get(k) != v["kind"] for k, v in labels.items() if v["kind"] in plays.KINDS))
    keys, mids, found, seen = seen_plays()
    # Labels made while building the trial are offered again only where the model disagrees strongly.
    todo = np.array([i for i, k in enumerate(keys) if k not in labels or (labels[k]["by"] != "you" and k in info["doubted"])], int)
    if len(todo):
        chances = plays.guess(model, seen[todo])
        for j in plays.queue(chances):
            i, best = todo[j], int(chances[j].argmax())
            out["queue"].append(dict(id=keys[i], match=str(mids[i]), title=titles[mids[i]], t=float(found[i, 0]),
                                     box=found[i, 1:].tolist(), guess=plays.KINDS[best], sure=float(chances[j][best])))
        out["queue"].sort(key=lambda q: q["match"])  # Fewer switches between videos.
    return out


@app.put("/api/plays")
def label_play(body: Play):
    mid = body.id.split("@")[0]
    if not match_file(mid).exists() or not plays_file(mid).exists():
        raise HTTPException(404, "No such match")
    with np.load(plays_file(mid)) as z:
        found = next((r for r in z["found"] if plays.key(mid, r[0], r[1:]) == body.id), None)
    if found is None:
        raise HTTPException(404, "No such moment")
    with edits:
        labels = plays.read_labels(PLAYS)
        if body.kind:
            old = labels.get(body.id, {})
            labels[body.id] = dict(match=mid, t=float(found[0]), box=found[1:].tolist(), kind=body.kind, by="you")
            if first := old.get("was") if old.get("by") == "you" else old:
                labels[body.id]["was"] = first  # what to go back to when this label is taken back
        else:
            old = labels.pop(body.id, {})
            if "was" in old:
                labels[body.id] = old["was"]
        write(PLAYS, labels)
    return dict(ok=True)


@app.post("/api/plays/train")
def train_plays():
    """Prepare any match that is new, then learn from every label."""
    if not TEACHABLE:
        raise HTTPException(403, "This copy cannot be retrained")

    def work():
        labels = plays.read_labels(PLAYS)
        for f in sorted(MATCHES.glob("*.json")):
            if plays_file(f.stem).exists():
                continue
            m = load(f.stem)
            progress = step(f"Finding plays in {m['title']}")
            data = features.extract(m["path"], cache=video.VIDEOS / f"{f.stem}.features.npz", has_audio=m["audio"])
            people, _ = players.describe(m["path"], data["boxes"], people_file(f.stem))
            plays.prepare(m["path"], data["boxes"], people, [(c["start"], c["end"]) for c in m["clips"]], plays_file(f.stem),
                          [(v["t"], v["box"]) for v in labels.values() if v["match"] == f.stem], progress)
        step("Learning from the labels")
        keys, mids, _, seen = seen_plays()
        labels = plays.read_labels(PLAYS)
        at, kinds = known_plays(keys, labels)
        if len(set(kinds)) < 2:
            raise ValueError("Label a few plays first")
        model = plays.fit(seen[at], kinds)
        result, held = plays.score(seen[at], kinds, mids[at],
                                   np.array([labels[keys[i]]["by"] != "you" or "was" in labels[keys[i]] for i in at]))
        before = None
        if MODEL.exists():
            with np.load(MODEL) as z:
                before = json.loads(str(z["info"]))["score"]
        doubted = [keys[i] for i, k, h in zip(at, kinds, held) if h[k] < .1 and h.max() > .8]
        info = dict(score=result, before=before, doubted=doubted, labels={keys[i]: plays.KINDS[k] for i, k in zip(at, kinds)})
        part = MODEL.with_suffix(".part.npz")
        np.savez(part, **model, info=json.dumps(info))
        part.replace(MODEL)

    start(work)
    return job


@app.get("/api/matches/{mid}/video")
def get_video(mid: str):
    return FileResponse(load(mid)["preview"])


@app.post("/api/reel")
def make_reel(body: Reel):
    """Export the kept clips of one match, or of several joined in the order given."""
    chosen = [load(mid) for mid in dict.fromkeys(body.matches)]
    keep = [(m["path"], c["start"], c["end"], m["audio"]) for m in chosen for c in m["clips"] if c["pick"] == "keep"]
    if not keep:
        raise HTTPException(422, "Add at least one clip first")
    title = body.name or (chosen[0]["title"] if len(chosen) == 1 else "Combined")
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip(" .")[:80] or "Volleyball"
    out = video.OUTPUT / f"{name} highlights.mp4"
    if len(chosen) > 1:  # A new mix must not replace another reel that has the same name.
        n = 2
        while out.exists():
            out = video.OUTPUT / f"{name} highlights ({n}).mp4"
            n += 1

    def work():
        video.export(keep, out, step("Making your reel"))
        job.update(output=str(out))

    start(work)
    return job


if __name__ == "__main__":
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{PORT}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
