"""Minimal mmCIF _atom_site Cα parser (text or line iterator)."""
import re

TOKEN_RE = re.compile(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+")
ALT_OK = {".", "?", "A", "", "1"}


def unquote(tok):
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
        return tok[1:-1]
    return tok


def _idx(cols, *names):
    for n in names:
        if n in cols:
            return cols.index(n)
    return None


def parse_atom_site_ca(line_iter, want_chains=None, want_acc=None):
    """Yield dicts for polymer Cα rows. Optional filters: author chain IDs, UniProt accession."""
    want_chains = {c for c in (want_chains or []) if c}
    want_acc = (want_acc or "").split("-")[0] or None
    header, cols, buf = None, None, []
    for raw in line_iter:
        line = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
        s = line.strip()
        if cols is None:
            if header is None:
                if s == "loop_":
                    header = []
                continue
            if s.startswith("_"):
                header.append(s)
                continue
            if header and header[0].startswith("_atom_site."):
                cols = [c.split(".", 1)[-1] for c in header]
                buf = []
                # fall through: this line is the first data row
            else:
                header = [] if s != "loop_" else []
                if s == "loop_":
                    header = []
                else:
                    header = None
                continue
        if cols is not None:
            if (not s) or s.startswith(";"):
                continue
            if s.startswith("#") or s == "loop_" or (s.startswith("_") and not s.startswith("_atom_site.")):
                cols, header, buf = None, ([] if s == "loop_" else None), []
                continue
            buf.extend(unquote(t) for t in TOKEN_RE.findall(s))
            rec = _emit_rows(buf, cols, want_chains, want_acc)
            for item in rec:
                yield item


def _emit_rows(buf, cols, want_chains, want_acc):
    width = len(cols)
    out = []
    ix = _idx(cols, "label_atom_id")
    ax = _idx(cols, "auth_atom_id")
    gx = _idx(cols, "group_PDB")
    x = _idx(cols, "Cartn_x")
    y = _idx(cols, "Cartn_y")
    z = _idx(cols, "Cartn_z")
    sid = _idx(cols, "label_seq_id")
    auth_seq = _idx(cols, "auth_seq_id")
    auth_ch = _idx(cols, "auth_asym_id")
    lab_ch = _idx(cols, "label_asym_id")
    alt = _idx(cols, "label_alt_id")
    unp_acc = _idx(cols, "pdbx_sifts_xref_db_acc", "pdbx_sifts_unp_acc")
    unp_num = _idx(cols, "pdbx_sifts_xref_db_num", "pdbx_sifts_unp_num")
    unp_db = _idx(cols, "pdbx_sifts_xref_db_name")
    if x is None or y is None or z is None:
        buf.clear()
        return out
    while len(buf) >= width:
        r = buf[:width]
        del buf[:width]
        atom = r[ix] if ix is not None else (r[ax] if ax is not None else "")
        if (atom or "").strip().strip("\"'") != "CA":
            continue
        if gx is not None and r[gx] != "ATOM":
            continue
        if alt is not None and r[alt] not in ALT_OK:
            continue
        ch = r[auth_ch] if auth_ch is not None else (r[lab_ch] if lab_ch is not None else "")
        if want_chains and ch not in want_chains:
            continue
        acc = ""
        if unp_acc is not None:
            acc = (r[unp_acc] or "").split("-")[0]
        if unp_db is not None and r[unp_db] not in ("UNP", "UniProt", "unp", ".", "?", ""):
            if want_acc:
                continue
        if want_acc and acc and acc != want_acc:
            continue
        try:
            xyz = (float(r[x]), float(r[y]), float(r[z]))
        except (TypeError, ValueError):
            continue
        seq = None
        if sid is not None and r[sid] not in (".", "?"):
            try:
                seq = int(r[sid])
            except ValueError:
                seq = None
        unp = None
        if unp_num is not None and r[unp_num] not in (".", "?", ""):
            try:
                unp = int(r[unp_num])
            except ValueError:
                unp = None
        aseq = None
        if auth_seq is not None and r[auth_seq] not in (".", "?"):
            try:
                aseq = int(r[auth_seq])
            except ValueError:
                aseq = None
        out.append({"chain": ch, "acc": acc, "seq_id": seq, "unp": unp, "auth_seq": aseq, "xyz": xyz})
    return out


def parse_plddt_local(text):
    """Per-residue pLDDT from _ma_qa_metric_local, in residue order."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    vals = []
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_ma_qa_metric_local"):
                names = [c.split(".", 1)[-1] for c in cols]
                j = names.index("metric_value") if "metric_value" in names else None
                buf = []
                while i < n:
                    st = lines[i].strip()
                    if st.startswith("#") or st == "loop_" or (st.startswith("_") and not st.startswith("_ma_qa")):
                        break
                    buf.extend(unquote(t) for t in TOKEN_RE.findall(st))
                    while j is not None and len(buf) >= len(names):
                        try:
                            vals.append(float(buf[j]))
                        except ValueError:
                            vals.append(float("nan"))
                        buf = buf[len(names):]
                    i += 1
                return vals
        i += 1
    return vals
