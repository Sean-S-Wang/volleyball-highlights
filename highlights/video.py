"""Getting videos in (YouTube or a local file) and the finished reel out."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .features import ROOT

VIDEOS = ROOT / "data" / "videos"
OUTPUT = Path(os.environ.get("HIGHLIGHTS_OUTPUT", ROOT / "output"))
BROWSER_CODECS = {"h264", "vp9", "av1"}


def youtube_id(text):
    """The video id of a YouTube link, or None. Query extras such as &t= are ignored."""
    url = urlparse(text.strip())
    host = (url.hostname or "").removeprefix("www.").removeprefix("m.")
    if url.scheme not in ("http", "https"):
        return None
    if host == "youtu.be":
        vid = url.path.strip("/")
    elif host == "youtube.com":
        m = re.match(r"/(?:shorts|live|embed)/([^/]+)", url.path)
        vid = m.group(1) if m else parse_qs(url.query).get("v", [""])[0]
    else:
        return None
    return vid if re.fullmatch(r"[\w-]{11}", vid) else None


def probe(path):
    out = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name:format=duration",
         "-of", "json", str(path)], check=True, capture_output=True).stdout)
    streams = {s["codec_type"]: s["codec_name"] for s in out["streams"] if "codec_name" in s}
    if "video" not in streams:
        raise ValueError("That file has no video in it")
    return dict(duration=float(out["format"]["duration"]), video=streams["video"], audio="audio" in streams)


def fetch(source, progress):
    """Return (id, title, path) for a YouTube link or a file on this computer."""
    VIDEOS.mkdir(parents=True, exist_ok=True)
    if vid := youtube_id(source):
        from yt_dlp import YoutubeDL

        def hook(d):
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if d["status"] == "downloading" and total:
                progress(d["downloaded_bytes"] / total)

        path = VIDEOS / f"{vid}.mp4"
        # HDR versions (most phone uploads have one) fail in some ffmpeg builds and look washed out.
        fmt = "bv*[height<=1080][ext=mp4]"
        fmt = f"{fmt}[dynamic_range=SDR]+ba[ext=m4a]/{fmt}+ba[ext=m4a]/b[ext=mp4]/b"
        opts = dict(format=fmt, merge_output_format="mp4",
                    outtmpl=str(VIDEOS / "%(id)s.%(ext)s"), noplaylist=True, quiet=True, noprogress=True,
                    retries=5, progress_hooks=[hook])
        link = f"https://www.youtube.com/watch?v={vid}"
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(link, download=not path.exists())
        if not path.exists():
            raise RuntimeError("YouTube did not provide a video file")
        return vid, info.get("title") or vid, path

    path = Path(source.strip().strip('"'))
    if not path.is_file():
        raise ValueError("Paste a YouTube link, or the full path of a video on this computer")
    key = f"{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}"
    return "local-" + hashlib.sha1(key.encode()).hexdigest()[:12], path.stem, path.resolve()


def browser_copy(vid, path, info):
    """Phones often record HEVC, which many browsers cannot play: make a copy to review."""
    if info["video"] in BROWSER_CODECS and path.suffix.lower() in (".mp4", ".webm"):
        return path
    out = VIDEOS / f"{vid}.preview.mp4"
    if not out.exists():
        part = out.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", "scale=-2:720", *encoder(),
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(part)], check=True)
        part.replace(out)
    return out


_encoder = None


def encoder():
    """NVIDIA encoding when it works here, otherwise the CPU."""
    global _encoder
    if _encoder is None:
        test = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.1",
                               "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
        _encoder = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", "-b:v", "0"] if test.returncode == 0
                    else ["-c:v", "libx264", "-preset", "fast", "-crf", "20"])
    return _encoder


def frame_rate(path):
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                           "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    top, _, bottom = rate.strip().strip(",").partition("/")
    return float(top) / float(bottom or 1)


def export(clips, out, progress):
    """Join clips, given as (path, start, end, has_audio), into out."""
    paths = {c[0] for c in clips}
    same_shape = []
    if len(paths) > 1:
        # Joined parts must share one size and frame rate, or players freeze and stutter at the seams.
        fps = 60 if any(frame_rate(p) > 31 for p in paths) else 30
        same_shape = ["-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,"
                             f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp, names = Path(tmp), []
        for i, (path, start, end, has_audio) in enumerate(clips):
            # Uncompressed audio in the parts keeps sound and picture aligned across the joins.
            audio = ([] if has_audio else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"])
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path),
                 *audio, "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0", "-t", f"{end - start:.3f}",
                 *same_shape, *encoder(), "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                 str(tmp / f"{i:04}.mkv")], check=True)
            names.append(f"file '{i:04}.mkv'")
            progress((i + 1) / len(clips))
        (tmp / "list.txt").write_text("\n".join(names))
        part = tmp / "reel.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(tmp / "list.txt"), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(part)], check=True)
        part.replace(out)
