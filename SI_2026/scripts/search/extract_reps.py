#!/usr/bin/env python3
"""Stream UniRef30_2021_03 a3m.ffdata and write one representative sequence per cluster."""

import sys
import os

OUT = "/path/to/server_data/msa_depth_48/uniref30_2021_03_reps.fasta"
LOG = "/path/to/server_data/msa_depth_48/extract_reps.log"
EXAMPLE = "/path/to/server_data/msa_depth_48/multimember_example.txt"
SIZE = 171469032756  # bytes of UniRef30_2021_03_a3m.ffdata inside the tar

def log(msg):
    with open(LOG, "a") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)

def representative(record: bytes):
    """Return (accession, sequence) from one ffdata A3M record."""
    if not record:
        return None, None
    lines = record.split(b"\n")
    acc = None
    first = lines[0]
    if first.startswith(b"#"):
        token = first[1:].split()[0]
        if token.startswith(b"UniRef100_"):
            acc = token.split(b"_", 1)[1].decode("ascii", "replace")
    # Parse headers and sequences. Prefer a non-consensus sequence whose
    # header contains the representative accession. Fall back to the
    # consensus sequence, which equals the representative when n=1.
    header = None
    buf = []
    seqs = []
    for line in lines:
        if line.startswith(b">") or line.startswith(b"#"):
            if header is not None:
                seqs.append((header, b"".join(buf)))
            header = line
            buf = []
        else:
            buf.append(line.strip())
    if header is not None:
        seqs.append((header, b"".join(buf)))

    chosen = None
    if acc:
        acc_b = acc.encode()
        for h, s in seqs:
            if acc_b in h and b"consensus" not in h.lower() and s:
                chosen = s
                break
    if chosen is None:
        for h, s in seqs:
            if b"consensus" not in h.lower() and s and not h.startswith(b"#"):
                chosen = s
                break
    if chosen is None:
        for h, s in seqs:
            if s:
                chosen = s
                break
    if not acc or not chosen:
        return acc, None
    seq = "".join(chr(c) for c in chosen if chr(c).isalpha()).upper()
    return acc, seq or None

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(LOG, "w").close()
    src = sys.stdin.buffer
    header = src.read(512)
    if not header.startswith(b"UniRef30_2021_03_a3m.ffdata"):
        log("unexpected tar header: " + header[:60].decode("ascii", "replace"))
        sys.exit(1)
    log("ffdata_bytes " + str(SIZE))
    remaining = SIZE
    pending = b""
    n = 0
    written = 0
    skipped = 0
    example_saved = False
    with open(OUT, "w") as out:
        while remaining > 0:
            want = min(8 * 1024 * 1024, remaining)
            chunk = src.read(want)
            if not chunk:
                log("early EOF remaining " + str(remaining))
                break
            remaining -= len(chunk)
            pending += chunk
            parts = pending.split(b"\0")
            pending = parts.pop()
            for rec in parts:
                n += 1
                if not example_saved and b" n=1 " not in rec[:400]:
                    open(EXAMPLE, "wb").write(rec[:4000])
                    example_saved = True
                    log("saved multimember example at record " + str(n))
                acc, seq = representative(rec)
                if acc and seq:
                    out.write(">" + acc + "\n" + seq + "\n")
                    written += 1
                else:
                    skipped += 1
                if n % 200000 == 0:
                    log(f"records {n} written {written} skipped {skipped} remaining {remaining}")
                    out.flush()
        if pending.strip(b"\0"):
            n += 1
            acc, seq = representative(pending.strip(b"\0"))
            if acc and seq:
                out.write(">" + acc + "\n" + seq + "\n")
                written += 1
            else:
                skipped += 1
    log(f"DONE records {n} written {written} skipped {skipped}")

if __name__ == "__main__":
    main()
