#!/usr/bin/env python3
"""Look up PDB chemical-component parents for leftover parenthetical codes."""
import json
import time
import urllib.request
from pathlib import Path

SRC = Path("/path/to/project/template_esm/paren_codes.tsv")
DEST = Path("/path/to/project/template_esm/residue_parents.tsv")
URL = "https://data.rcsb.org/graphql"
QUERY = """query($ids:[String!]!){
  chem_comps(comp_ids:$ids){
    rcsb_id
    chem_comp{ type name one_letter_code mon_nstd_parent_comp_id }
  }
}"""
PEPTIDE = {
    "L-peptide linking",
    "D-peptide linking",
    "peptide linking",
    "peptide-like",
}
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
USER = {
    "CAS": "C", "YCM": "C", "CSX": "C", "CSS": "C", "SMC": "C",
    "CGU": "E", "HIC": "H", "CRO": "TYG",
}


def usable(letter):
    if not letter or letter in {"X", "?"}:
        return False
    if letter in {"U", "O", "B", "Z"}:
        return True
    return all(ch in STANDARD for ch in letter)


def fetch(ids):
    body = json.dumps({"query": QUERY, "variables": {"ids": ids}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        payload = json.load(resp)
    if payload.get("errors"):
        raise SystemExit(json.dumps(payload["errors"])[:500])
    found = {}
    for row in payload["data"]["chem_comps"]:
        if not row or not row.get("rcsb_id"):
            continue
        chem = row.get("chem_comp") or {}
        parents = chem.get("mon_nstd_parent_comp_id") or []
        found[row["rcsb_id"]] = {
            "type": chem.get("type") or "",
            "name": (chem.get("name") or "").replace("\t", " ").replace("\n", " "),
            "one": chem.get("one_letter_code") or "",
            "parents": ",".join(parents),
        }
    return found


def main():
    rows = []
    for line in SRC.read_text().splitlines()[1:]:
        code, n = line.split("\t")
        rows.append((code, int(n)))
    found = {}
    ids = [code for code, _ in rows]
    for start in range(0, len(ids), 40):
        chunk = ids[start:start + 40]
        for attempt in range(4):
            try:
                found.update(fetch(chunk))
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"retry {chunk[0]} {exc}", flush=True)
                time.sleep(2)
        print(f"fetched {min(start + 40, len(ids))}/{len(ids)}", flush=True)
        time.sleep(0.15)
    lines = ["code\tchains\ttype\tname\tone_letter\tparents\taction\treplacement\tsource"]
    n_map = n_skip = 0
    for code, n in rows:
        info = found.get(code)
        if info is None:
            lines.append(f"{code}\t{n}\t\t\t\t\tskip\t\tmissing")
            n_skip += 1
            continue
        letter = info["one"]
        action, repl, source = "skip", "", "ccd"
        if code in USER:
            repl = USER[code]
            action = "map"
            source = "user"
            if letter and letter != repl:
                source = "user_overrides_ccd"
        elif info["type"] in PEPTIDE and usable(letter):
            action, repl, source = "map", letter, "ccd"
        if action == "map":
            n_map += 1
        else:
            n_skip += 1
        name = info["name"].replace('"', "'")
        lines.append(
            f"{code}\t{n}\t{info['type']}\t{name}\t{letter}\t{info['parents']}\t{action}\t{repl}\t{source}"
        )
    DEST.write_text("\n".join(lines) + "\n")
    print(f"map {n_map} skip {n_skip} wrote {DEST}")


if __name__ == "__main__":
    main()
