"""Template captions for the semantic branch.

Four slots only, deliberately coarse: count, shape, azimuth, contrast level.
Coarse is the point. If the caption carried exact radii and permittivities
the text branch would be an oracle and the ablation would mean nothing.
"""

import numpy as np

COUNT_WORD = {1: "one", 2: "two", 3: "three"}
NUM_WORD = {1: "one", 2: "two", 3: "three"}


def quadrant(cx, cy, L):
    """3x3 azimuth cell of a target centre."""
    bx = L / 6.0
    ax = "left" if cx < -bx else ("right" if cx > bx else "center")
    ay = "lower" if cy < -bx else ("upper" if cy > bx else "middle")
    if ax == "center" and ay == "middle":
        return "the center"
    if ax == "center":
        return f"the {ay} middle"
    if ay == "middle":
        return f"the {ax} middle"
    return f"the {ay} {ax}"


def _count_phrase(n):
    return COUNT_WORD[n]


def _shape_phrase(targets):
    shapes = [t["shape"] for t in targets]
    if len(set(shapes)) == 1:
        from .targets import SHAPE_ADJ
        return f"{SHAPE_ADJ[shapes[0]]} target" + ("s" if len(shapes) > 1 else "")
    parts = []
    for s in dict.fromkeys(shapes):
        cnt = shapes.count(s)
        from .targets import SHAPE_ADJ
        adj = SHAPE_ADJ[s]
        if cnt == 1:
            parts.append(f"one {adj} target")
        else:
            parts.append(f"{NUM_WORD[cnt]} {adj} targets")
    return " and ".join(parts)


def _az_phrase(targets, L):
    qs = list(dict.fromkeys(quadrant(t["cx"], t["cy"], L) for t in targets))
    if len(qs) == 1:
        return f"located at {qs[0]}"
    return "located at " + ", ".join(qs[:-1]) + f" and {qs[-1]}"


def make_caption(meta, L):
    from .targets import SHAPE_ADJ

    targets = meta["targets"]
    level = meta["level"]
    contrast = "low contrast" if level == 0 else "high contrast"
    n = len(targets)
    if len({t["shape"] for t in targets}) == 1:
        adj = SHAPE_ADJ[targets[0]["shape"]]
        head = f"{COUNT_WORD[n]} {adj} target" + ("s" if n > 1 else "")
    else:
        head = _shape_phrase(targets)
    return f"{head} {_az_phrase(targets, L)}, {contrast}."
