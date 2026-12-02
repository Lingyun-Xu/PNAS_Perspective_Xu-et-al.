#!/usr/bin/env python3
"""Resume download of the current NCBI nr BLAST volumes."""
import fcntl
import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

DEST = Path("/path/to/server_data/genEra/nr")
BASE = "https://ftp.ncbi.nlm.nih.gov/blast/db/"


def listing():
    html = urllib.request.urlopen(BASE, timeout=90).read().decode("utf-8", "replace")
    names = re.findall(r'href="(nr\.\d+\.tar\.gz)"', html)
    if not names:
        raise SystemExit("no nr volumes in the NCBI listing")
    return names


def md5_ok(path, md5_path):
    text = md5_path.read_text().strip().split()
    expect = text[0].lower()
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expect


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-c", "--tries=20", "--timeout=60", "-O", str(dest), url], check=True)


def write_pal(names):
    good = DEST / "nr.pal.good"
    if good.exists() and good.stat().st_size > 0:
        (DEST / "nr.pal").write_bytes(good.read_bytes())
        print("restored nr.pal.good", flush=True)
        return
    prefixes = [name[: -len(".tar.gz")] for name in names]
    text = "TITLE    Non-redundant protein sequences (nr)\nDBLIST    " + " ".join(prefixes) + "\n"
    (DEST / "nr.pal").write_text(text)
    print(f"wrote nr.pal volumes {len(prefixes)}", flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    lock = open(DEST / "download.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    names = listing()
    print(f"volumes {len(names)}", flush=True)
    for i, name in enumerate(names, 1):
        tar = DEST / name
        md5 = DEST / (name + ".md5")
        mark = DEST / (name + ".ok")
        if mark.exists():
            print(f"skip {name}", flush=True)
            continue
        print(f"get {i}/{len(names)} {name}", flush=True)
        fetch(BASE + name + ".md5", md5)
        fetch(BASE + name, tar)
        if not md5_ok(tar, md5):
            print(f"MD5_FAIL {name}", flush=True)
            tar.unlink(missing_ok=True)
            raise SystemExit(75)
        mark.write_text("ok\n")
        print(f"ok {name}", flush=True)
    write_pal(names)
    print("NR_DOWNLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
