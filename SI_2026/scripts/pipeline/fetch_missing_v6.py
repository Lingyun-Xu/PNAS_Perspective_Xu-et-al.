"""Fetch v6 mmCIF files for proteomes that have no v6 tar on the EBI FTP site.

Accessions come from the v4 proteome tar. For each accession the AFDB API gives
the current model URLs; every returned AF-{accession}-F* model is kept. Files are
written into a tar with the same layout as the EBI proteome tars, so the
extractor can treat all proteomes alike. Missing accessions are logged.
"""
import gzip
import io
import re
import sys
import tarfile
import time
from pathlib import Path

import requests

V4_DIR = Path("/path/to/server_data/work/EXTRACT_AF2_Info/extract_AF2_model_organisms")
OUT_DIR = Path("/path/to/server_data/afdb_v6/tars")
API = "https://alphafold.ebi.ac.uk/api/prediction/{}"
PAUSE = 0.1

PROTEOMES = {
    "UP000325664_1352_ENTFC": "UP000325664_1352_ENTFC_v4.tar",
    "UP000020681_1299332_MYCUL": "UP000020681_1299332_MYCUL_v4.tar",
}

ENTRY_RE = re.compile(r"AF-([A-Z0-9]+(?:-\d+)?)-F\d+-model_v\d+\.cif\.gz$")


def v4_accessions(tar_path):
    accs = []
    with tarfile.open(tar_path, "r") as tar:
        for name in tar.getnames():
            m = ENTRY_RE.search(name)
            if m:
                accs.append(m.group(1))
    return sorted(set(accs))


def get(session, url, tries=5):
    for k in range(tries):
        try:
            r = session.get(url, timeout=90)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed after {tries} tries: {url}")


def fetch(label, v4_name, session):
    out_tar = OUT_DIR / f"{label}_v6_from_api.tar"
    done = OUT_DIR / f"{out_tar.name}.done"
    if done.exists():
        print(f"{label}: already done")
        return
    accs = v4_accessions(V4_DIR / v4_name)
    print(f"{label}: {len(accs)} accessions from v4", flush=True)
    missing = []
    n_files = 0
    tmp = out_tar.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as tar:
        for i, acc in enumerate(accs, 1):
            r = get(session, API.format(acc))
            time.sleep(PAUSE)
            models = r.json() if r is not None else []
            models = [m for m in models
                      if re.fullmatch(rf"AF-{re.escape(acc)}-F\d+", m.get("entryId", ""))]
            if not models:
                missing.append(acc)
                continue
            for m in models:
                url = m.get("cifUrl")
                if not url:
                    missing.append(acc)
                    continue
                c = get(session, url)
                time.sleep(PAUSE)
                if c is None:
                    missing.append(acc)
                    continue
                name = url.rsplit("/", 1)[-1] + ".gz"
                data = gzip.compress(c.content)
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = int(time.time())
                tar.addfile(info, io.BytesIO(data))
                n_files += 1
            if i % 500 == 0:
                print(f"{label}: {i}/{len(accs)} queried, {n_files} files, "
                      f"{len(missing)} missing", flush=True)
    tmp.rename(out_tar)
    (OUT_DIR / f"{label}_v6_missing.txt").write_text("\n".join(missing) + "\n")
    done.touch()
    print(f"{label}: {n_files} files, {len(missing)} accessions without a v6 model")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "afdb-v6-fetch (academic research)"
    for label, v4_name in PROTEOMES.items():
        fetch(label, v4_name, session)


if __name__ == "__main__":
    sys.exit(main())
