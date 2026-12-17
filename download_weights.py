"""Download and unpack the ScafScan weights (models/) and the component library (library/).

python download_weights.py                    # download from the Zenodo data record (ZENODO_RECORD below)
python download_weights.py --url URL          # another location holding the archives (URL of the folder, without file name)
python download_weights.py --from-dir FOLDER  # archives already downloaded into FOLDER (no network access)
The archives and every unpacked file are checked against weights_md5.json.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# Record number of the Zenodo data record that holds the archives (the number after /records/ in the record URL).
# DOI of the record: 10.5281/zenodo.25064448. Downloads work once the record is published; until then use --from-dir or --url.
ZENODO_RECORD = "25064448"
ROOT = Path(__file__).resolve().parent
MANUAL = ("Download {names} by hand from https://doi.org/10.5281/zenodo.25064448 (or obtain them from the authors) into one "
          "folder and run: python download_weights.py --from-dir FOLDER")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def url_of(name, base):
    if base:
        return f"{base.rstrip('/')}/{name}"
    return f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}?download=1"


def download(url, dest, names):
    part = dest.with_name(dest.name + ".part")
    try:
        urllib.request.urlretrieve(url, part)
    except (urllib.error.URLError, OSError) as e:
        part.unlink(missing_ok=True)
        try:
            dest.parent.rmdir()  # remove the temporary folder if no archive was downloaded; completed archives are kept
        except OSError:
            pass
        detail = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else str(getattr(e, "reason", e))
        hint = (" The Zenodo record is probably not public yet." if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404)
                else "")
        sys.exit(f"Download of {url} failed ({detail}).{hint}\n" + MANUAL.format(names=" and ".join(names)))
    part.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="folder URL holding the archives (default: the Zenodo data record)")
    ap.add_argument("--from-dir", help="folder holding the downloaded archives")
    ap.add_argument("--dest", default=str(ROOT), help="folder into which models/ and library/ are unpacked (default: the repository)")
    a = ap.parse_args()
    table = json.load(open(ROOT / "weights_md5.json", encoding="utf-8"))
    names = list(table["files"])
    dest = Path(a.dest)
    if a.from_dir:
        missing = [n for n in names if not (Path(a.from_dir) / n).exists()]
        if missing:
            sys.exit(f"{a.from_dir}: {', '.join(missing)} not found. " + MANUAL.format(names=" and ".join(names)))
    tmp = dest / "models" / "_download"
    for name, info in table["files"].items():
        if a.from_dir:
            p = Path(a.from_dir) / name
        else:
            tmp.mkdir(parents=True, exist_ok=True)
            p = tmp / name
            if not p.exists() or md5(p) != info["md5"]:
                print(f"downloading {name} ({info['size'] / 1e6:.0f} MB)...", flush=True)
                download(url_of(name, a.url), p, names)
        if md5(p) != info["md5"]:
            sys.exit(f"{p}: MD5 mismatch ({md5(p)} != {info['md5']}); download the archive again.")
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
        print(f"{name}: MD5 OK, unpacked into {dest}")
    shutil.rmtree(tmp, ignore_errors=True)
    for name, files in table["contents"].items():
        for rel, h in files.items():
            if md5(dest / rel) != h:
                sys.exit(f"{rel}: MD5 mismatch after unpacking")
    print("Done. Check the weights with: python verify_weights.py; test the installation with: python self_test.py")


if __name__ == "__main__":
    main()
