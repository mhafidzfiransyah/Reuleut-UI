import json


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u else 0


def load(name):
    return json.load(open(f"eval/{name}/l.json", encoding="utf-8"))["elements"]


def match(gts, dets, thr=0.5):
    """Return set indeks deteksi yang cocok dengan GT (greedy)."""
    used = set()
    for g in gts:
        best, bi = 0, None
        for i, d in enumerate(dets):
            if i in used:
                continue
            v = iou(g[1:], (d["bbox"]["x"], d["bbox"]["y"], d["bbox"]["w"], d["bbox"]["h"]))
            if v > best:
                best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi)
    return used
