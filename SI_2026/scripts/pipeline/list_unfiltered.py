#!/usr/bin/env python3
"""List every object under s3://openfold/uniclust30_unfiltered/."""

import urllib.request
import xml.etree.ElementTree as ET

NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
OUT = "/path/to/server_data/neff_v6/unfiltered_zips.tsv"
BASE = "https://s3.amazonaws.com/openfold?list-type=2&prefix=uniclust30_unfiltered/&max-keys=1000"

def main():
    token = None
    n = 0
    total = 0
    with open(OUT, "w") as out:
        while True:
            url = BASE
            if token:
                url += "&continuation-token=" + urllib.request.quote(token)
            xml = urllib.request.urlopen(url, timeout=120).read()
            root = ET.fromstring(xml)
            for c in root.findall("s:Contents", NS):
                key = c.find("s:Key", NS).text
                size = int(c.find("s:Size", NS).text)
                out.write(f"{key}\t{size}\n")
                n += 1
                total += size
            trunc = root.find("s:IsTruncated", NS)
            if trunc is None or trunc.text != "true":
                break
            token = root.find("s:NextContinuationToken", NS).text
            print("listed", n, "bytes", total, flush=True)
    print("ZIPS", n)
    print("BYTES", total)
    print("GB", round(total / 1e9, 2))

if __name__ == "__main__":
    main()
