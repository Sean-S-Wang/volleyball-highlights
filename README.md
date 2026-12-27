# Volleyball highlights

Paste a match video, get it cut into rallies, choose the good ones, export a reel. Everything runs on this computer.

## Install on Windows

For Windows 10 or 11 with an NVIDIA graphics card. No programming needed.

1. Download [Volleyball-Highlights.zip](https://github.com/Sean-S-Wang/volleyball-highlights/releases/latest/download/Volleyball-Highlights.zip).
2. Right-click it and choose "Extract All".
3. In the new folder, double-click Install. `READ ME FIRST.txt` there explains the rest.

## From full match to rallies

**1. Open the app and add your match.** Open Volleyball Highlights from the desktop. It opens in your browser. Paste a YouTube link and press **Find rallies**.

![The home page with a YouTube link pasted in, next to the Find rallies button](docs/1-paste-link.png)

For a video on your computer, right-click the file, choose "Copy as path", and paste that instead.

**2. Wait while it finds the rallies.** This takes a few minutes, longer for long videos. The bar shows how far along it is.

![A progress bar that reads Finding the ball and players, 86%](docs/2-progress.png)

**3. Your match opens, cut into rallies.** Each row on the right is one rally, with when it starts and how long it lasts. The time between rallies is left out. Click a rally to watch it, then press **A** to add it to your reel or **S** to skip it.

![A match open in the app, with the video on the left and a list of 37 rallies on the right](docs/3-rallies.jpg)

## Setup from the code

Needs Python and [ffmpeg](https://ffmpeg.org/). An NVIDIA GPU makes detection much faster.

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

## Use

    .venv\Scripts\python.exe -m highlights.app

Your browser opens the app. Paste a YouTube link or the path of a video file, then press A to add a rally to the reel or S to skip it. To say why you added it, press 1 to 5 instead of A: kill, ace, block, dig or rally. Tags are optional and do not change the reel. Reels are saved in `output/`.

To make one reel from several matches, tick them on the home page. They play in the order you tick them.

## How it works

A detector finds the ball ten times a second. While the ball keeps going above head height, a rally is on. Videos that were already cut into rallies are recognised by their many cuts and split there instead.

**Following a player:** choose "Follow a player" and click them in the video. The app recognises them by clothing and build for that match, and shows the rallies where the ball reaches them. It misses some touches, so "Show all rallies" is always there. If the box lands on somebody else, use "Wrong person?" and click the right one.

**Best bets first:** with a player chosen, this lists the rallies where they most likely attacked at the top, then the rest of what auto-select would choose. The first time, it watches their jumps, which takes a few minutes. It changes only the order you review in: the picks and the reel are the same either way.

**Teach it to recognise plays:** what it learns decides the order of "Best bets first". Auto-select does not use it. The home screen links to it. It loops a moment with one player marked and says what it thinks they did. Press A if that is right, 1 to 5 for attack, serve, block, dig or pass, set, D if they did not touch the ball, or S if you cannot tell. Label anyone on court, not only the player you follow. Retrain learns from the labels, which are kept in `data/plays.json`.

**Auto-select highlights:** with a player chosen, this keeps the rallies where they served or touched the ball and their team won, plus any rally where they dug a ball down low, won or lost. The winner is worked out from who serves next, by how the players stand. Quick tosses back for the next serve are left out, though some slip through. Treat it as a shortlist to trim. With nobody chosen, it keeps every point won by the team nearest the camera. It never changes a rally you already judged, and can be undone.

## Giving it to somebody else

    .venv\Scripts\python.exe -m tools.make_installer

This makes `dist/Volleyball-Highlights.zip`, for Windows with an NVIDIA graphics card. They unzip it and double-click Install. It holds the app and the trained play model, not your videos, picks or labels. Their copy cannot be retrained, because the labels are not in it. To update them, send a new zip: installing over the old one keeps their matches.

## Checking accuracy

`tools/match_reel.py` finds which moments of the source videos a finished reel used. `python -m tools.evaluate LABELS.json` scores rally detection against them.
