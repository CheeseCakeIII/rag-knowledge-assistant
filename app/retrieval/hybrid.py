from __future__ import annotations
from typing import Dict, List, Tuple

def fuse_scores(
    dense: List[Tuple[int, float]],
    bm25: List[Tuple[int, float]],
    alpha: float,
) -> List[Tuple[int, float]]:
    # Normalize to 0..1 by max
    def norm(pairs):
        if not pairs:
            return {}
        mx = max(s for _, s in pairs) or 1.0
        return {cid: (s / mx) for cid, s in pairs}

    d = norm(dense)
    b = norm(bm25)

    ids = set(d) | set(b)
    fused: Dict[int, float] = {}
    for cid in ids:
        fused[cid] = alpha * d.get(cid, 0.0) + (1 - alpha) * b.get(cid, 0.0)

    out = list(fused.items())
    out.sort(key=lambda x: x[1], reverse=True)
    return out
