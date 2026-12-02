#!/usr/bin/env python3
"""Build Foldseek query DB from staged plant CIFs on the analysis server (/path/to/server_data)."""
import subprocess
from pathlib import Path

ROOT = Path("/path/to/server_data/foldseek_plants")
CIF = ROOT / "query_cif"
DB = ROOT / "queryDB"
BIN = ROOT / "bin" / "foldseek"
TMP = ROOT / "tmp_createdb"


def main():
    if (ROOT / "QUERY_DB_DONE").exists() and DB.exists():
        print("query db already built", flush=True)
        return
    if not BIN.exists():
        raise SystemExit(f"foldseek binary missing: {BIN}")
    n = sum(1 for p in CIF.glob("AF-*-F1.cif.gz") if p.stat().st_size > 1000)
    if n < 100000:
        raise SystemExit(f"only {n} query cifs")
    print(f"query cifs {n:,}", flush=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for path in ROOT.glob("queryDB*"):
        if path == BIN.parent:
            continue
        if path.is_dir():
            subprocess.run(["rm", "-rf", str(path)], check=False)
        elif path.name.startswith("queryDB"):
            path.unlink()
    cmd = [str(BIN), "createdb", str(CIF), str(DB), "--threads", "8"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    (ROOT / "QUERY_DB_DONE").write_text(f"{n}\n")
    print("QUERY_DB_DONE", flush=True)


if __name__ == "__main__":
    main()
