def _inside_frac(inner, outer):
    """Fraksi luas kotak `inner` (dict bbox) yang berada di dalam kotak `outer`."""
    ix = max(0, min(inner["x"] + inner["w"], outer["x"] + outer["w"]) - max(inner["x"], outer["x"]))
    iy = max(0, min(inner["y"] + inner["h"], outer["y"] + outer["h"]) - max(inner["y"], outer["y"]))
    area = inner["w"] * inner["h"]
    return (ix * iy) / area if area else 0.0


def suppress_artifacts(elements, img_width=1000, img_height=1000):
    """Membuang artefak deteksi: pembungkus tipis (wrapper), fragmen di dalam tombol/input,
    duplikat satu kelas, isi kotak silang (X), serta baris teks/bingkai terbuka."""
    small = ("Button", "Input Field", "Icon / Avatar", "Other")
    drop = set()
    canvas_area = img_width * img_height

    # 0. Pembungkus tipis (grup search dll.) yang memuat >= 2 komponen kecil, atau memuat Input lebih ramping
    for o in elements:
        if o["label"] not in ("Input Field", "Other") or o["bbox"]["h"] > 80:
            continue
        kids = [e for e in elements if e is not o
                and e["label"] in ("Button", "Input Field", "Icon / Avatar")
                and _inside_frac(e["bbox"], o["bbox"]) >= 0.85]
        has_slimmer_input = any(
            k["label"] == "Input Field" and k["bbox"]["h"] <= 0.70 * o["bbox"]["h"] and k["bbox"]["w"] >= 0.50 * o["bbox"]["w"]
            for k in kids
        )
        if len(kids) >= 2 or has_slimmer_input:
            drop.add(o["id"])

    # 1. Fragmen: elemen kecil yang hampir seluruhnya berada di dalam Button/Input yang lebih besar
    for e in elements:
        if e["label"] not in small or e["id"] in drop:
            continue
        for o in elements:
            if o is e or o["id"] in drop or o["label"] not in ("Button", "Input Field"):
                continue
            if o["bbox"]["w"] * o["bbox"]["h"] > e["bbox"]["w"] * e["bbox"]["h"] and _inside_frac(e["bbox"], o["bbox"]) >= 0.85:
                drop.add(e["id"])

    # 2. Duplikat satu kelas: kotak lebih kecil yang tumpang tindih > 50% dengan kotak sekelas yang lebih besar
    for e in elements:
        if e["label"] not in ("Button", "Input Field", "Icon / Avatar") or e["id"] in drop:
            continue
        for o in elements:
            if o is e or o["label"] != e["label"] or o["id"] in drop:
                continue
            if o["bbox"]["w"] * o["bbox"]["h"] > e["bbox"]["w"] * e["bbox"]["h"] and _inside_frac(e["bbox"], o["bbox"]) > 0.5:
                drop.add(e["id"])

    # 3. Isi kotak silang (X): garis diagonal bukan komponen. Hanya Button/Input (overlay) yang dipertahankan
    for o in elements:
        if o["label"] != "Image / Banner" or not o.get("has_cross"):
            continue
        for e in elements:
            if e is o or e["label"] in ("Button", "Input Field", "Header"):
                continue
            if _inside_frac(e["bbox"], o["bbox"]) >= 0.85 and e["bbox"]["w"] * e["bbox"]["h"] < o["bbox"]["w"] * o["bbox"]["h"]:
                drop.add(e["id"])

    # 4. Artefak garis teks placeholder (tepi kiri & kanan lemah) dan bingkai kanvas terbuka
    for e in elements:
        if e["id"] in drop or e.get("has_cross"):
            continue
        bx = e["bbox"]
        area = bx["w"] * bx["h"]
        s_min = e.get("side_min", 1.0)
        s_avg = e.get("side_avg", 1.0)
        s_lr = e.get("side_max_lr", 1.0)
        if e["label"] in ("Input Field", "Button", "Other"):
            if s_lr < 0.30 or (s_min < 0.22 and s_avg < 0.45):
                drop.add(e["id"])
        # Elemen "Other" yang tumpang tindih > 50% dengan Header adalah fragmen toolbar header
        if e["label"] == "Other":
            for h_elem in elements:
                if h_elem["label"] == "Header" and _inside_frac(e["bbox"], h_elem["bbox"]) >= 0.50:
                    drop.add(e["id"])
                    break
        elif e["label"] == "Container / Card":
            if s_min < 0.15 or (s_min < 0.22 and area > 0.15 * canvas_area):
                drop.add(e["id"])
        # Elemen kecil yang menempel langsung di tepi luar foto (stiker/potongan meja)
        if e["label"] != "Header" and area < 0.02 * canvas_area:
            if bx["x"] <= 2 or bx["y"] <= 2 or bx["x"] + bx["w"] >= img_width - 2 or bx["y"] + bx["h"] >= img_height - 2:
                drop.add(e["id"])

    return [e for e in elements if e["id"] not in drop]


def classify_elements(elements, img_width, img_height):
    """
    Tahap 3: Memberikan label pada setiap elemen UI menggunakan aturan if-else
    berdasarkan simbol silang (X), luas, ukuran piksel, rasio aspek (AR), dan posisi.
    """
    canvas_area = img_width * img_height

    for elem in elements:
        bbox = elem["bbox"]
        w = bbox["w"]
        h = bbox["h"]
        y = bbox["y"]

        area = w * h
        ar = elem["aspect_ratio"]
        cy = y + (h / 2)  # Titik tengah vertikal elemen

        # Prioritas 1: Kotak dengan garis silang (X) -> Image / Banner
        if elem.get("has_cross", False):
            label = "Image / Banner"
        # Prioritas 2: Header di 16% area paling atas dan memanjang lebar
        elif ar > 3.3 and cy < 0.20 * img_height and w > 0.40 * img_width and h < 0.25 * img_height:
            label = "Header"
        # Prioritas 3: Container / Card (kotak besar > 5% layar atau kotak sedang yang tinggi)
        elif area > 0.05 * canvas_area or (w > 120 and h > 80):
            label = "Container / Card"
        # Prioritas 4: Icon / Avatar (hanya untuk kotak kecil hampir persegi!)
        elif 0.7 <= ar <= 1.3 and w <= 120 and h <= 120:
            label = "Icon / Avatar"
        # Prioritas 5: Input Field (memanjang, cukup lebar, dan tingginya tipis <= 75 px)
        elif (ar > 3.0 and w >= 0.22 * img_width and h <= 75 and cy >= 0.12 * img_height) or (ar >= 5.0 and w >= 0.12 * img_width and h <= 60):
            label = "Input Field"
        # Prioritas 6: Button (persegi panjang sedang atau tombol tipis pendek)
        elif (1.4 <= ar <= 3.0 and h <= 70) or (ar > 3.0 and w < 0.22 * img_width and h <= 60):
            label = "Button"
        else:
            label = "Other"

        elem["label"] = label

    # Hanya satu Header: pertahankan yang terluas, sisanya diturunkan jadi Container / Other
    headers = [e for e in elements if e["label"] == "Header"]
    if len(headers) > 1:
        keep = max(headers, key=lambda e: e["bbox"]["w"] * e["bbox"]["h"])
        for e in headers:
            if e is not keep:
                e["label"] = "Container / Card" if e["bbox"]["h"] > 80 else "Other"

    elements = suppress_artifacts(elements, img_width, img_height)

    # Buang elemen "Other" yang berupa garis/strip vertikal tipis, strip horizontal ekstrem (toolbar browser), atau sangat kecil
    elements = [
        e for e in elements
        if not (e["label"] == "Other" and (
            e["aspect_ratio"] < 0.4 or e["aspect_ratio"] > 10.0 or e["bbox"]["w"] * e["bbox"]["h"] < 0.01 * canvas_area
        ))
    ]

    # Selaraskan label deretan ikon: Button kecil yang sejajar horizontal dengan >= 2 Icon / Avatar adalah Icon / Avatar
    icons = [e for e in elements if e["label"] == "Icon / Avatar"]
    if len(icons) >= 2:
        for e in elements:
            if e["label"] != "Button":
                continue
            bx = e["bbox"]
            if bx["w"] <= 95 and bx["h"] <= 65 and e["aspect_ratio"] <= 1.7:
                cy = bx["y"] + bx["h"] / 2.0
                cx = bx["x"] + bx["w"] / 2.0
                same_row = [
                    ic for ic in icons
                    if abs((ic["bbox"]["y"] + ic["bbox"]["h"] / 2.0) - cy) <= 25
                    and abs((ic["bbox"]["x"] + ic["bbox"]["w"] / 2.0) - cx) <= 260
                    and 0.6 <= bx["h"] / max(ic["bbox"]["h"], 1) <= 1.6
                ]
                if len(same_row) >= 2:
                    e["label"] = "Icon / Avatar"

    return elements



