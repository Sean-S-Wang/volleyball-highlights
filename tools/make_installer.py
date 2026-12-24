"""Build the zip to give to somebody else: python -m tools.make_installer

It holds the app and the trained play model, and none of your videos, picks or labels.
"""
import io
import json
import zipfile

import numpy as np

from highlights.features import ROOT

INSTALLER = ROOT / "installer"
OUT = ROOT / "dist" / "Volleyball-Highlights.zip"
TOP = "Volleyball Highlights/"


def model():
    """The trained model without the list of labelled moments, which names your videos."""
    with np.load(ROOT / "data" / "plays-model.npz") as z:
        held = {k: z[k] for k in ("mean", "std", "w", "b")}
    out = io.BytesIO()
    np.savez(out, **held, info=json.dumps(dict(score=None, before=None, doubted=[], labels={})))
    return out.getvalue()


def text(f):
    """Windows line endings, which batch files need."""
    return f.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("READ ME FIRST.txt", "Install.bat", "install.ps1"):
            z.writestr(TOP + name, text(INSTALLER / name))
        for name in ("Start.bat", "start.py", "packages.txt"):
            z.writestr(TOP + "app/" + name, text(INSTALLER / name))
        for f in sorted((ROOT / "highlights").iterdir()):
            if f.suffix in (".py", ".html"):
                z.writestr(f"{TOP}app/highlights/{f.name}", text(f))
        z.writestr(TOP + "app/data/plays-model.npz", model())
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
