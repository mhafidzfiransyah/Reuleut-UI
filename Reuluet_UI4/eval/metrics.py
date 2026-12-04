"""Hitung precision/recall/label-accuracy terhadap eval/gt.json (IoU >= 0.5)."""
import json, os
IOU_T = 0.5


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u else 0


gt_all = json.load(open("eval/gt.json", encoding="utf-8"))
T = dict(tp=0, det=0, gt=0, lab=0)
print(f"{'gambar':24}{'det':>4}{'gt':>4}{'prec':>7}{'rec':>7}{'label':>7}")
for name, gts in gt_all.items():
    dets = json.load(open(f"eval/{name}/l.json", encoding="utf-8"))["elements"]
    used, matched, lab_ok = set(), 0, 0
    for g in gts:
        best, bi = 0, None
        for i, d in enumerate(dets):
            if i in used:
                continue
            v = iou(g[1:], (d["bbox"]["x"], d["bbox"]["y"], d["bbox"]["w"], d["bbox"]["h"]))
            if v > best:
                best, bi = v, i
        if bi is not None and best >= IOU_T:
            used.add(bi); matched += 1
            lab_ok += dets[bi]["label"] == g[0]
    p = matched / len(dets) if dets else 0
    r = matched / len(gts)
    la = lab_ok / matched if matched else 0
    print(f"{name:24}{len(dets):>4}{len(gts):>4}{p:>7.0%}{r:>7.0%}{la:>7.0%}")
    T["tp"] += matched; T["det"] += len(dets); T["gt"] += len(gts); T["lab"] += lab_ok
print(f"{'TOTAL':24}{T['det']:>4}{T['gt']:>4}{T['tp']/T['det']:>7.0%}{T['tp']/T['gt']:>7.0%}{T['lab']/max(T['tp'],1):>7.0%}")
print(f"akurasi deteksi+label benar (benar/GT): {T['lab']/T['gt']:.0%}")
