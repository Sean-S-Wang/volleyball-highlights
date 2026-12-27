"""Reading and writing the small JSON files that hold matches, picks and labels."""
import json
import time


def patiently(act):
    """Windows refuses a file for an instant while it is being replaced, backed up or scanned: try again."""
    for _ in range(100):
        try:
            return act()
        except PermissionError:
            time.sleep(.02)
    return act()


def read(f):
    return json.loads(patiently(lambda: f.read_text(encoding="utf-8")))


def write(f, data):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    patiently(lambda: tmp.replace(f))
