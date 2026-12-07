"""Fetch the raw datasets into data/raw/ (nothing here is committed to git).

* UCI HAR: the ORIGINAL release (it contains 'Inertial Signals'); the Kaggle copy has
  only the 561 engineered features and is not enough.
* MotionSense: the GitHub repo's A_DeviceMotion_data.zip.
Skips anything already present. Confirm each dataset against its own README before
trusting the layout assumptions in src/har/datasets.py.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
SOURCES = {
    "uci_har": ("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
                "train"),   # file/folder that proves it is already extracted
    "motionsense": ("https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip",
                    "A_DeviceMotion_data"),
}


def fetch(name):
    url, marker = SOURCES[name]
    dest = RAW / name
    if (dest / marker).exists():
        print(f"{name}: already present")
        return
    print(f"{name}: downloading {url}")
    dest.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(url).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(dest)
    if name == "uci_har":
        # The UCI zip nests a second archive / folder; flatten if needed.
        nested = dest / "UCI HAR Dataset"
        if nested.exists():
            for p in nested.iterdir():
                p.rename(dest / p.name)
    print(f"{name}: done")


if __name__ == "__main__":
    for n in (sys.argv[1:] or SOURCES):
        fetch(n)
