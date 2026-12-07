"""Download the raw datasets into data/raw/ (skips what is already there).

UCI HAR: the ORIGINAL release (it has the raw 'Inertial Signals'; the Kaggle copy only has features).
MotionSense: A_DeviceMotion_data.zip from the dataset's GitHub repo.
Check each dataset's own README if something looks different from what har.py expects.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"
SOURCES = {
    "uci_har": ("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip", "train"),
    "motionsense": ("https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip", "A_DeviceMotion_data"),
}

for name in (sys.argv[1:] or SOURCES):
    url, marker = SOURCES[name]
    dest = RAW / name
    if (dest / marker).exists():
        print(name, "already there")
        continue
    print(name, "downloading", url)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read())) as z:
        z.extractall(dest)
    nested = dest / "UCI HAR Dataset"            # the UCI zip nests everything in one folder
    if nested.exists():
        for p in nested.iterdir():
            p.rename(dest / p.name)
    junk = dest / "__MACOSX"                     # the MotionSense zip contains Mac junk files
    if junk.exists():
        import shutil
        shutil.rmtree(junk)
    print(name, "done")
