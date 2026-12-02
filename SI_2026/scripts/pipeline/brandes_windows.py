"""Brandes tiling for sequences longer than the ESM-2 window.

workstation of 1,022 residues grow from both ends with an overlap of 511.
If the two central windows overlap by less than 511, one centered window
is added. This is the intervals() recursion in ntranoslab/esm-variants.

Edge weights follow the published sigmoid (scale 16, shoulder 256).
The true N-terminus and C-terminus stay at weight 1. At each residue the
window weights are divided so they sum to 1. The protein vector is the
mean of those residue vectors.
"""
import numpy as np

WINDOW = 1022
MIN_OVERLAP = 511
SIGMOID_S = 16


def window_spans(length, min_overlap=MIN_OVERLAP, max_len=WINDOW):
    """Return half-open [start, end) spans covering range(length)."""
    if length <= max_len:
        return [(0, length)]

    def rec(start, size, parts):
        if size <= max_len:
            if len(parts) >= 2 and (parts[-2][1] - 1) - parts[-1][0] < min_overlap:
                mid = start + size // 2
                half = max_len // 2
                parts = parts + [(mid - half, mid + half)]
            return parts
        parts = parts + [
            (start, start + max_len),
            (start + size - max_len, start + size),
        ]
        cut = max_len - min_overlap
        return rec(start + cut, size - 2 * cut, parts)

    spans = rec(0, length, [])
    spans.sort()
    for start, end in spans:
        if start < 0 or end > length or end - start != max_len:
            raise RuntimeError(f"bad window {(start, end)} for length {length}")
    covered = np.zeros(length, dtype=bool)
    for start, end in spans:
        covered[start:end] = True
    if not covered.all():
        raise RuntimeError(f"tiling leaves gaps for length {length}")
    return spans


def edge_weight(kind, win_len, shoulder, scale):
    """kind is n_terminus, c_terminus, or internal."""
    weight = np.ones(win_len, dtype=np.float64)
    pos = np.arange(shoulder)
    rise = 1.0 / (1.0 + np.exp(-(pos - shoulder / 2.0) / scale))
    fall = 1.0 / (1.0 + np.exp((pos - shoulder / 2.0) / scale))
    if kind in ("c_terminus", "internal"):
        weight[:shoulder] = rise
    if kind in ("n_terminus", "internal"):
        weight[-shoulder:] = fall
    return weight


def normalized_weights(length, spans, min_overlap=MIN_OVERLAP, scale=SIGMOID_S):
    """One weight array per span. Weights at each residue sum to 1."""
    shoulder = int(np.round(min_overlap / 2.0))
    raw = []
    last = len(spans) - 1
    for i, (start, end) in enumerate(spans):
        if len(spans) == 1:
            kind = "internal"
        elif i == 0:
            kind = "n_terminus"
        elif i == last:
            kind = "c_terminus"
        else:
            kind = "internal"
        raw.append((start, edge_weight(kind, end - start, shoulder, scale)))
    total = np.zeros(length, dtype=np.float64)
    for start, weight in raw:
        total[start:start + len(weight)] += weight
    if np.any(total <= 0):
        raise RuntimeError("a residue received zero window weight")
    return [(start, weight / total[start:start + len(weight)]) for start, weight in raw]
