import cv2
import numpy as np


def _boxes_overlap_or_near(b1, b2, margin=30):
    """Mengecek apakah dua bounding box beririsan atau berdekatan."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    return not (
        x1 + w1 + margin < x2 or
        x2 + w2 + margin < x1 or
        y1 + h1 + margin < y2 or
        y2 + h2 + margin < y1
    )


def _overlap_ratio(b1, b2):
    """Menghitung rasio tumpang tindih dua kotak terhadap luas kotak yang lebih kecil."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = (ix2 - ix1) * (iy2 - iy1)
    min_area = min(w1 * h1, w2 * h2)
    return inter_area / min_area if min_area > 0 else 0.0


def _is_inside(inner, outer):
    """Mengecek apakah kotak inner berada di dalam kotak outer."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx, cy = ix + iw / 2, iy + ih / 2
    return ox <= cx <= ox + ow and oy <= cy <= oy + oh


def _has_diagonal_cross(binary, box, gray=None):
    """Deteksi silang (X) dengan Hough: butuh garis diagonal naik DAN turun yang panjang di dalam kotak.
    Jika garis terlalu tipis sehingga hilang di binary, fallback ke Canny ringan pada gray."""
    x, y, w, h = box
    if w < 60 or h < 40:
        return False

    def _check(edge_img, thr, min_frac, gap, expect_deg=None):
        eh, ew = edge_img.shape[:2]
        diag = (ew * ew + eh * eh) ** 0.5
        lines = cv2.HoughLinesP(edge_img, 1, np.pi / 180, threshold=thr,
                                minLineLength=int(min_frac * diag), maxLineGap=gap)
        if lines is None:
            return False
        down = up = False
        for l in lines[:, 0]:
            dx, dy = l[2] - l[0], l[3] - l[1]
            if dx == 0:
                continue
            ang = np.degrees(np.arctan2(dy, dx))
            if ang > 90:
                ang -= 180
            if ang < -90:
                ang += 180
            if expect_deg is not None:
                if abs(ang - expect_deg) <= 18:
                    down = True
                elif abs(ang + expect_deg) <= 18:
                    up = True
            else:
                if 15 <= ang <= 75:
                    down = True
                elif -75 <= ang <= -15:
                    up = True
        return down and up

    if _check(binary[y:y + h, x:x + w], thr=30, min_frac=0.25, gap=25):
        return True

    if gray is not None and w >= 120 and h >= 80:
        px, py = max(4, int(0.06 * w)), max(4, int(0.06 * h))
        roi_g = gray[y + py:y + h - py, x + px:x + w - px]
        if roi_g.size > 0:
            ed = cv2.Canny(cv2.GaussianBlur(roi_g, (3, 3), 0), 25, 75)
            expect_deg = float(np.degrees(np.arctan2(h, w)))
            if 15 <= expect_deg <= 75 and _check(ed, thr=35, min_frac=0.28, gap=20, expect_deg=expect_deg):
                return True

    return False


def _side_scores(binary, box):
    """Mengembalikan (min_side, avg_side, max_lr) dari 4 tepi kotak dengan pita adaptif."""
    x, y, w, h = box
    H, W = binary.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0, 0.0, 0.0
    bh = max(6, min(14, int(0.15 * h)))
    bw = max(6, min(14, int(0.15 * w)))
    t = binary[y0:min(y0 + bh, y1), x0:x1].max(axis=0).mean() / 255.0
    b = binary[max(y1 - bh, y0):y1, x0:x1].max(axis=0).mean() / 255.0
    l = binary[y0:y1, x0:min(x0 + bw, x1)].max(axis=1).mean() / 255.0
    r = binary[y0:y1, max(x1 - bw, x0):x1].max(axis=1).mean() / 255.0
    return float(min(t, b, l, r)), float((t + b + l + r) / 4.0), float(max(l, r))


def border_support(binary, box, band=5):
    """Fraksi tepi kotak (pita tebal `band`) yang berisi tinta. Kotak UI asli punya tepi yang hampir utuh."""
    x, y, w, h = box
    H, W = binary.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    top = binary[y0:min(y0 + band, y1), x0:x1].max(axis=0).mean()
    bot = binary[max(y1 - band, y0):y1, x0:x1].max(axis=0).mean()
    lef = binary[y0:y1, x0:min(x0 + band, x1)].max(axis=1).mean()
    rig = binary[y0:y1, max(x1 - band, x0):x1].max(axis=1).mean()
    return float((top + bot + lef + rig) / 4) / 255.0


def detect_elements(cleaned_binary, min_area=1000, stroke_tolerance=25, gray=None):
    """
    Tahap 2: Mencari bentuk komponen UI dari citra biner.
    - Mengabaikan bingkai kanvas terluar dan coretan teks kecil
    - Menghapus kontur ganda akibat ketebalan garis spidol
    - Mengenali kotak bersilang (X) sebagai Image / Banner utuh
    """
    img_h, img_w = cleaned_binary.shape[:2]
    canvas_area = img_w * img_h

    contours, hierarchy = cv2.findContours(
        cleaned_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]

    # Hitung properti dasar setiap kontur
    raw_info = []
    for i, c in enumerate(contours):
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        c_area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True) if peri > 0 else []
        fill_ratio = (c_area / area) if area > 0 else 0

        raw_info.append({
            "idx": i,
            "parent": hierarchy[i][3],
            "box": (x, y, w, h),
            "area": area,
            "verts": len(approx),
            "fill": fill_ratio,
        })

    # Langkah A: Tandai kontur yang valid (buang bingkai luar, noise, teks, & garis ganda)
    skip_indices = set()
    cross_parent_indices = set()

    for info in raw_info:
        i = info["idx"]
        x, y, w, h = info["box"]
        area = info["area"]
        p_idx = info["parent"]

        # 1. Abaikan bingkai terluar kertas/kanvas (> 85% layar)
        if area > 0.85 * canvas_area:
            skip_indices.add(i)
            continue

        # 2. Abaikan noise kecil, garis pinggir tipis, dan coretan teks
        if area < min_area or w < 25 or h < 20:
            skip_indices.add(i)
            continue
        # Abaikan garis vertikal/horizontal yang terlalu kurus (bukan kotak)
        if (w < 35 and h > 150) or (h < 18 and w > 150):
            skip_indices.add(i)
            continue
        # Kotak/ikon UI asli memiliki tingkat keterisian (fill) yang tinggi (>= 0.65)
        # Coretan teks atau garis terbuka memiliki fill yang rendah atau sudut acak
        if info["verts"] > 6 and info["fill"] < 0.68:
            skip_indices.add(i)
            continue
        if area < 5000 and info["fill"] < 0.65 and not (info["verts"] <= 4 and 0.40 <= info["fill"] <= 0.60):
            skip_indices.add(i)
            continue

        # 3. Abaikan kontur ganda (batas dalam dari garis spidol tebal)
        if p_idx != -1 and p_idx not in skip_indices:
            px, py, pw, ph = raw_info[p_idx]["box"]
            if (
                abs(pw - w) <= stroke_tolerance and
                abs(ph - h) <= stroke_tolerance and
                abs(px - x) <= stroke_tolerance and
                abs(py - y) <= stroke_tolerance
            ):
                skip_indices.add(i)
                continue

    # Langkah B: Cek kotak yang di dalamnya berisi segitiga silang (X)
    # Kasus 1: Kotak utuh memiliki >= 2 anak segitiga
    children_map = {}
    for info in raw_info:
        if info["idx"] in skip_indices:
            continue
        p = info["parent"]
        children_map.setdefault(p, []).append(info)

    for info in raw_info:
        i = info["idx"]
        if i in skip_indices or info["fill"] < 0.70:
            continue
        kids = children_map.get(i, [])
        tri_kids = [k for k in kids if k["verts"] <= 4 and 0.40 <= k["fill"] <= 0.62]
        if len(tri_kids) >= 2:
            cross_parent_indices.add(i)
            for tk in tri_kids:
                skip_indices.add(tk["idx"])

    # Kasus 2: Segitiga besar silang (X) yang berdiri sendiri (seperti Hero Banner)
    standalone_tris = [
        info for info in raw_info
        if info["idx"] not in skip_indices
        and info["verts"] <= 5
        and 0.40 <= info["fill"] <= 0.60
    ]

    merged_banners = []
    used_tris = set()
    for t in standalone_tris:
        if t["idx"] in used_tris:
            continue
        group = [t]
        used_tris.add(t["idx"])
        # Gabungkan segitiga lain yang berdekatan
        changed = True
        while changed:
            changed = False
            for other in standalone_tris:
                if other["idx"] in used_tris:
                    continue
                if any(_boxes_overlap_or_near(g["box"], other["box"], margin=8) for g in group):
                    group.append(other)
                    used_tris.add(other["idx"])
                    changed = True

        # Jika ada >= 3 segitiga membentuk satu kotak silang X, gabungkan jadi 1 Image/Banner
        if len(group) >= 3:
            min_x = min(g["box"][0] for g in group)
            min_y = min(g["box"][1] for g in group)
            max_x = max(g["box"][0] + g["box"][2] for g in group)
            max_y = max(g["box"][1] + g["box"][3] for g in group)
            merged_banners.append((min_x, min_y, max_x - min_x, max_y - min_y))
            for g in group:
                skip_indices.add(g["idx"])

    # Kumpulkan seluruh kandidat kotak bersih
    clean_boxes = []
    for info in raw_info:
        i = info["idx"]
        if i in skip_indices:
            continue
        # Buang segitiga tunggal sisa silang yang tidak punya pasangan
        if info["verts"] <= 4 and 0.40 <= info["fill"] <= 0.60 and info["area"] < 15000:
            continue
        clean_boxes.append({
            "box": info["box"],
            "has_cross": i in cross_parent_indices
        })

    for b_box in merged_banners:
        clean_boxes.append({
            "box": b_box,
            "has_cross": True
        })

    # Hapus kotak duplikat yang saling bertumpuk > 60% (ambil yang lebih besar)
    clean_boxes.sort(key=lambda item: item["box"][2] * item["box"][3], reverse=True)
    dedup_boxes = []
    for item in clean_boxes:
        is_dup = False
        for kept in dedup_boxes:
            thr = 0.40 if kept["box"][3] <= 80 else 0.60
            if _overlap_ratio(item["box"], kept["box"]) > thr:
                a_item = item["box"][2] * item["box"][3]
                a_kept = kept["box"][2] * kept["box"][3]
                # Buang jika ukurannya mirip ATAU jika kept adalah kotak tipis (seperti Input/Button)
                if a_item / a_kept > 0.45 or (kept["box"][3] <= 80 and a_item / a_kept > 0.50):
                    is_dup = True
                    break
        if not is_dup:
            dedup_boxes.append(item)

    # Deteksi silang X tambahan lewat Hough (untuk kotak sketsa tangan & garis tipis)
    for item in dedup_boxes:
        bx, by, bw, bh = item["box"]
        n_inside = sum(1 for o in dedup_boxes if o is not item and _is_inside(o["box"], item["box"]))
        if not item["has_cross"] and 8000 < bw * bh < 0.6 * canvas_area and n_inside <= 1:
            item["has_cross"] = _has_diagonal_cross(cleaned_binary, item["box"], gray=gray)

    # Pulihkan ikon kecil persegi di dalam kotak pembungkus tipis (mis. grup search) yang tertutup oleh MORPH_CLOSE 5x5
    if gray is not None:
        fine_bin = cv2.adaptiveThreshold(
            cv2.GaussianBlur(gray, (5, 5), 0), 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 18
        )
        fine_bin = cv2.morphologyEx(fine_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        recovered = []
        for item in dedup_boxes:
            wx, wy, ww, wh = item["box"]
            if wh > 80 or ww > 0.45 * img_w or wy > 0.25 * img_h:
                continue
            # Cek hanya pada pembungkus yang memang sudah memuat sub-komponen (mis. input search)
            has_child = any(
                o is not item and o["box"][2] * o["box"][3] < ww * wh and _is_inside(o["box"], item["box"])
                for o in dedup_boxes
            )
            if not has_child:
                continue
            roi_f = fine_bin[wy:wy + wh, wx:wx + ww]
            f_cnts, _ = cv2.findContours(roi_f, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for fc in f_cnts:
                fx, fy, fw, fh = cv2.boundingRect(fc)
                if not (25 <= fw <= 75 and 25 <= fh <= 75 and fw * fh >= min_area):
                    continue
                far = fw / fh
                if not (0.75 <= far <= 1.33):
                    continue
                if cv2.contourArea(fc) / (fw * fh) < 0.82:
                    continue
                cand = (wx + fx, wy + fy, fw, fh)
                if any(_overlap_ratio(cand, o["box"]) > 0.30 for o in dedup_boxes if o is not item and o["box"][2] * o["box"][3] < ww * wh):
                    continue
                if any(_overlap_ratio(cand, r["box"]) > 0.30 for r in recovered):
                    continue
                s_min, _, _ = _side_scores(fine_bin, cand)
                if s_min >= 0.70:
                    recovered.append({"box": cand, "has_cross": False})
        dedup_boxes.extend(recovered)

    # Urutkan dari atas ke bawah, lalu kiri ke kanan agar ID-nya rapi
    dedup_boxes.sort(key=lambda item: (item["box"][1], item["box"][0]))

    # Tentukan relasi parent_id berdasarkan posisi (kotak terkecil yang membungkusnya)
    elements = []
    for idx, item in enumerate(dedup_boxes, start=1):
        x, y, w, h = item["box"]
        min_s, avg_s, max_lr = _side_scores(cleaned_binary, (x, y, w, h))
        elements.append({
            "border_support": round(border_support(cleaned_binary, (x, y, w, h)), 3),
            "side_min": round(min_s, 3),
            "side_avg": round(avg_s, 3),
            "side_max_lr": round(max_lr, 3),
            "id": idx,
            "parent_id": None,
            "has_cross": item["has_cross"],
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "aspect_ratio": round(w / h, 2) if h > 0 else 0
        })

    for elem in elements:
        e_box = (elem["bbox"]["x"], elem["bbox"]["y"], elem["bbox"]["w"], elem["bbox"]["h"])
        e_area = elem["bbox"]["w"] * elem["bbox"]["h"]
        best_parent = None
        best_area = float("inf")

        for candidate in elements:
            if candidate["id"] == elem["id"]:
                continue
            c_box = (
                candidate["bbox"]["x"], candidate["bbox"]["y"],
                candidate["bbox"]["w"], candidate["bbox"]["h"]
            )
            c_area = candidate["bbox"]["w"] * candidate["bbox"]["h"]
            if c_area > e_area and _is_inside(e_box, c_box) and c_area < best_area:
                best_parent = candidate["id"]
                best_area = c_area

        elem["parent_id"] = best_parent

    return elements



