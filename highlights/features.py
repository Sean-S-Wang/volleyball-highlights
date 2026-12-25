"""Per-video signals: people, ball and audio. Results are cached next to the video."""
import queue
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

FPS = 10
WIDTH, HEIGHT = 1280, 720
AUDIO_RATE = 16000
ROOT = Path(__file__).resolve().parent.parent
PERSON, BALL = 0, 32


def _decode(path, before, scale, fps, skip=0):
    """Yield letterboxed BGR frames from ffmpeg, then return whether it got through the whole video."""
    vf = f"fps={fps},{scale},pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", *before, "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if before else None)
    size = WIDTH * HEIGHT * 3
    try:
        while len(buf := proc.stdout.read(size)) == size:
            if skip:
                skip -= 1
                continue
            yield np.frombuffer(buf, np.uint8).reshape(HEIGHT, WIDTH, 3)
        return proc.wait() == 0
    finally:
        proc.kill()
        proc.wait()


def read_frames(path, fps=FPS):
    """Yield letterboxed BGR frames at a fixed rate, decoded by the graphics card if it can."""
    fit = f"{WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease"
    done = 0
    frames = _decode(path, ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                     f"scale_cuda={fit}:format=nv12:interp_algo=bilinear,hwdownload,format=nv12", fps)
    while True:
        try:
            yield next(frames)
            done += 1
        except StopIteration as end:
            if end.value:
                return
            break
    # No NVIDIA card, or one that cannot decode this kind of video: carry on with the CPU.
    yield from _decode(path, [], f"scale={fit}", fps, skip=done)


def ahead(items, size=64):
    """The same items, prepared on another thread while the caller is busy."""
    ready, stop = queue.Queue(size), threading.Event()

    def put(kind, item):
        while not stop.is_set():
            try:
                return ready.put((kind, item), timeout=.2)
            except queue.Full:
                pass

    def work():
        try:
            for item in items:
                put("item", item)
                if stop.is_set():
                    break
            put("end", None)
        except Exception as e:
            put("error", e)
        finally:
            items.close()

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            kind, item = ready.get()
            if kind == "error":
                raise item
            if kind == "end":
                return
            yield item
    finally:
        stop.set()


def thumbnail(frame):
    return cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)


def graphics():
    """What the graphics card can take: (half precision works, memory in GB)."""
    import torch
    if not torch.cuda.is_available():
        return False, 8
    card = torch.cuda.get_device_properties(0)
    # GTX 16 cards give empty results in half precision.
    return "GTX 16" not in card.name, card.total_memory / 1e9


def detect(path, progress=None, look=None):
    """Find people and balls, and measure how much the picture changes between frames.

    Returns rows of [frame, class, confidence, x1, y1, x2, y2], and one change value per frame.
    `look(frame number, frame, rows)`, if given, is called for every frame, in order, on another thread.
    """
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel("ERROR")
    model = YOLO(str(ROOT / "models" / "yolo11m.pt"))
    half, memory = graphics()
    batch = 16 if memory > 7 else 4
    rows, frames, index, change, last = [], [], 0, [], None
    looking, looks = ThreadPoolExecutor(1), deque()

    def flush():
        nonlocal index
        first, start = index, len(rows)
        # Low threshold for the ball, which is small and blurred; people are filtered below.
        for r in model.predict(frames, imgsz=WIDTH, conf=0.05, classes=[PERSON, BALL],
                               half=half, verbose=False):
            for box in r.boxes.data.cpu().numpy():
                x1, y1, x2, y2, conf, cls = box
                if cls == BALL or conf >= 0.3:
                    rows.append((index, cls, conf, x1, y1, x2, y2))
            index += 1
        if look:
            found = np.array(rows[start:], np.float32).reshape(-1, 7)
            looks.append(looking.submit(
                lambda held: [look(first + i, f, found[found[:, 0] == first + i]) for i, f in enumerate(held)], frames[:]))
            if len(looks) > 4:  # Do not let frames pile up in memory.
                looks.popleft().result()
        frames.clear()
        if progress:
            progress(index)

    for frame in ahead(read_frames(path)):
        thumb = thumbnail(frame)
        change.append(0.0 if last is None else float(np.abs(thumb - last).mean()))
        last = thumb
        frames.append(frame)
        if len(frames) == batch:
            flush()
    if frames:
        flush()
    for waiting in looks:
        waiting.result()
    looking.shutdown()
    return np.array(rows, np.float32).reshape(-1, 7), np.array(change, np.float32)


def load_audio(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def extract(path, progress=None, cache=None, has_audio=True, look=None):
    path = Path(path)
    cache = cache or path.with_suffix(".features.npz")
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    boxes, change = detect(path, progress, look)
    data = dict(boxes=boxes, frames=np.array(len(change)), change=change, audio=load_audio(path) if has_audio else np.zeros(0, np.float32))
    part = cache.with_suffix(".part.npz")
    np.savez_compressed(part, **data)
    part.replace(cache)
    return data


if __name__ == "__main__":
    import time
    for p in sys.argv[1:]:
        t = time.time()
        d = extract(p)
        b = d["boxes"]
        n = int(d["frames"])
        for c in (0.05, 0.15, 0.3):
            seen = len(np.unique(b[(b[:, 1] == BALL) & (b[:, 2] >= c), 0])) / n
            print(f"{Path(p).stem}: ball conf>={c}: in {seen:.0%} of frames")
        print(f"  {n} frames, {(b[:, 1] == PERSON).sum() / n:.1f} people/frame, {time.time() - t:.0f}s", flush=True)
