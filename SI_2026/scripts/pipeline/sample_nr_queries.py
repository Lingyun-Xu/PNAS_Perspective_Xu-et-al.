#!/usr/bin/env python3
"""Stratified sample of the 47 v6 proteomes for one GenEra nr search.

50 proteins from each proteome, seed 20261009. Ten chunks, and each chunk
holds 5 proteins from every proteome, so a finished prefix of the run is
still balanced. Headers in the FASTA files are bare accessions.
"""
import random
from pathlib import Path

FASTA_DIR = Path("/path/to/server_data/conservation/fastas")
META = Path("/path/to/server_data/conservation/query_meta.tsv")
OUT = Path("/path/to/server_data/genEra/sample")
N_PER = 50
N_CHUNKS = 10
SEED = 20261009


def read_fasta(path):
    header, seq = None, []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq)
                header, seq = line[1:].strip().split()[0], []
            else:
                seq.append(line.strip())
    if header is not None:
        yield header, "".join(seq)


def taxids():
    found = {}
    with META.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        proteome_i = header.index("proteome")
        tax_i = header.index("ncbi_taxonomy_id")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            found.setdefault(fields[proteome_i], fields[tax_i])
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chunk_dir = OUT / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    species = taxids()
    rng = random.Random(SEED)
    chosen = []
    for proteome in sorted(species):
        records = list(read_fasta(FASTA_DIR / f"{proteome}.fa"))
        if len(records) < N_PER:
            raise SystemExit(f"{proteome} has {len(records)} proteins, need {N_PER}")
        pick = rng.sample(records, N_PER)
        rng.shuffle(pick)
        for index, (accession, seq) in enumerate(pick):
            chosen.append((index % N_CHUNKS, proteome, species[proteome], accession, seq))
    manifest = OUT / "sample_ids.tsv"
    with manifest.open("w") as handle:
        handle.write("chunk\tproteome\ttaxid\tdb_accession\n")
        for chunk, proteome, taxid, accession, _seq in chosen:
            handle.write(f"{chunk:02d}\t{proteome}\t{taxid}\t{accession}\n")
    handles = {}
    counts = {}
    try:
        for chunk, proteome, _taxid, accession, seq in chosen:
            if chunk not in handles:
                handles[chunk] = (chunk_dir / f"chunk_{chunk:02d}.fa").open("w")
                counts[chunk] = {}
            handles[chunk].write(f">{accession}\n{seq}\n")
            counts[chunk][proteome] = counts[chunk].get(proteome, 0) + 1
    finally:
        for handle in handles.values():
            handle.close()
    per_chunk = {chunk: sum(counts[chunk].values()) for chunk in counts}
    print(f"proteins {len(chosen)} chunks {len(per_chunk)} per_chunk {sorted(per_chunk.values())}")
    print(f"proteomes {len(species)} per_proteome {N_PER} seed {SEED}")
    uneven = [chunk for chunk, proteomes in counts.items() if len(set(proteomes.values())) != 1]
    print(f"uneven_chunks {len(uneven)}")


if __name__ == "__main__":
    main()
