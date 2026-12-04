"""Renderer Gambar Digital Modern (PNG High-DPI & SVG) dari hasil deteksi sketsa wireframe.

Mengubah sketsa kasar menjadi mockup visual digital yang rapi:
1. Geometric Snapping: merapikan posisi & ukuran elemen yang miring/meleset pada sketsa tangan.
2. High-DPI Rendering (2x supersampling): sudut tumpul halus, drop shadow lembut, gradien,
   ikon vektor geometris, dan tipografi bersih.
3. Ekspor SVG: vektor siap edit di Figma / Illustrator / Canva.
"""
import copy
import html
import os
import statistics
from PIL import Image, ImageDraw, ImageFilter, ImageFont


_CARD_PALETTES = [
    ((224, 231, 255), (199, 210, 254), (67, 56, 202)),   # Indigo
    ((207, 250, 254), (186, 230, 253), (3, 105, 161)),   # Sky/Cyan
    ((237, 233, 254), (252, 231, 243), (109, 40, 217)),  # Violet/Pink
    ((209, 250, 229), (207, 250, 254), (4, 120, 87)),    # Emerald
    ((254, 243, 199), (255, 237, 213), (180, 83, 9)),    # Amber
]

_AVATAR_PALETTES = [
    ((224, 231, 255), (79, 70, 229)),
    ((220, 252, 231), (21, 128, 61)),
    ((252, 231, 243), (190, 24, 93)),
    ((224, 242, 254), (3, 105, 161)),
]


def _load_font(size, bold=False):
    candidates = (
        ["arialbd.ttf", "calibrib.ttf", "arial.ttf"]
        if bold
        else ["arial.ttf", "calibri.ttf"]
    )
    font_dir = r"C:\Windows\Fonts"
    for name in candidates:
        path = os.path.join(font_dir, name)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, max(8, int(size)))
            except Exception:
                pass
    return ImageFont.load_default()


def snap_layout(elements, img_w, img_h):
    """Merapikan koordinat sketsa tangan agar elemen sebaris/sekolom sejajar dan seragam."""
    snapped = copy.deepcopy(elements)

    # 1. Ratakan baris untuk Image Card kecil & Button sebaris
    for target_label in ("Image / Banner", "Button", "Icon / Avatar"):
        group_pool = [
            e for e in snapped
            if e["label"] == target_label
            and not (target_label == "Image / Banner" and e["bbox"]["w"] > 0.45 * img_w)
        ]
        used = set()
        for e in group_pool:
            if e["id"] in used:
                continue
            cy = e["bbox"]["y"] + e["bbox"]["h"] / 2.0
            row = [
                o for o in group_pool
                if o["id"] not in used
                and abs((o["bbox"]["y"] + o["bbox"]["h"] / 2.0) - cy) <= 48
                and 0.65 <= o["bbox"]["h"] / max(e["bbox"]["h"], 1) <= 1.5
            ]
            for r in row:
                used.add(r["id"])
            if len(row) >= 2:
                med_y = int(statistics.median(r["bbox"]["y"] for r in row))
                med_h = int(statistics.median(r["bbox"]["h"] for r in row))
                for r in row:
                    r["bbox"]["y"] = med_y
                    r["bbox"]["h"] = med_h
                    if target_label == "Icon / Avatar":
                        r["bbox"]["w"] = med_h

    # 2. Ratakan kolom untuk tumpukan Input Field (mis. form vertikal)
    inputs = [e for e in snapped if e["label"] == "Input Field"]
    used_in = set()
    for e in inputs:
        if e["id"] in used_in:
            continue
        cx = e["bbox"]["x"] + e["bbox"]["w"] / 2.0
        col = [
            o for o in inputs
            if o["id"] not in used_in
            and abs((o["bbox"]["x"] + o["bbox"]["w"] / 2.0) - cx) <= 35
            and 0.75 <= o["bbox"]["w"] / max(e["bbox"]["w"], 1) <= 1.33
        ]
        for c in col:
            used_in.add(c["id"])
        if len(col) >= 2:
            med_x = int(statistics.median(c["bbox"]["x"] for c in col))
            med_w = int(statistics.median(c["bbox"]["w"] for c in col))
            for c in col:
                c["bbox"]["x"] = med_x
                c["bbox"]["w"] = med_w

    return snapped


def _make_linear_gradient(size, c1, c2, diagonal=True):
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    base = Image.new("RGBA", (2, 2))
    px = base.load()
    px[0, 0] = (*c1, 255)
    px[1, 0] = (*((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2, (c1[2] + c2[2]) // 2), 255) if diagonal else (*c1, 255)
    px[0, 1] = (*((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2, (c1[2] + c2[2]) // 2), 255) if diagonal else (*c2, 255)
    px[1, 1] = (*c2, 255)
    return base.resize((w, h), Image.Resampling.BILINEAR)


def _rounded_mask(size, radius):
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    r = min(radius, w // 2, h // 2)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=r, fill=255)
    return mask


def _draw_shadow(canvas, box, radius, offset_y=8, blur=16, alpha=36):
    x, y, w, h = [int(v) for v in box]
    pad = blur * 2
    sh = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    r = min(radius, w // 2, h // 2)
    d.rounded_rectangle((pad, pad, pad + w - 1, pad + h - 1), radius=r, fill=(15, 23, 42, alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    canvas.alpha_composite(sh, (x - pad, y - pad + offset_y))


def _paste_gradient_rounded(canvas, box, c1, c2, radius):
    x, y, w, h = [int(v) for v in box]
    if w <= 2 or h <= 2:
        return
    grad = _make_linear_gradient((w, h), c1, c2, diagonal=True)
    mask = _rounded_mask((w, h), radius)
    grad.putalpha(mask)
    canvas.alpha_composite(grad, (x, y))


def _fit_text(draw, text, max_w, font):
    if draw.textlength(text, font=font) <= max_w:
        return text
    t = text
    while len(t) > 1 and draw.textlength(t + "...", font=font) > max_w:
        t = t[:-1]
    return t + "..."


def _point_in(px, py, b):
    return b["x"] <= px <= b["x"] + b["w"] and b["y"] <= py <= b["y"] + b["h"]


def _draw_image_icon(draw, cx, cy, size, color):
    s = size
    x0, y0, x1, y1 = cx - s, cy - s, cx + s, cy + s
    lw = max(2, int(s * 0.14))
    draw.rounded_rectangle((x0, y0, x1, y1), radius=max(4, int(s * 0.25)), outline=color, width=lw)
    mr = max(2, int(s * 0.16))
    draw.ellipse((cx - s * 0.45 - mr, cy - s * 0.38 - mr, cx - s * 0.45 + mr, cy - s * 0.38 + mr), fill=color)
    draw.line(
        [(x0 + s * 0.22, y1 - s * 0.28), (cx - s * 0.08, cy + s * 0.05), (cx + s * 0.22, cy + s * 0.35), (x1 - s * 0.22, cy - s * 0.12), (x1 - s * 0.15, y1 - s * 0.28)],
        fill=color, width=lw, joint="curve"
    )


def _draw_search_icon(draw, cx, cy, size, color):
    r = int(size * 0.45)
    lw = max(2, int(size * 0.15))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=lw)
    draw.line((cx + int(r * 0.7), cy + int(r * 0.7), cx + int(size * 0.85), cy + int(size * 0.85)), fill=color, width=lw)


def _draw_avatar_icon(draw, cx, cy, size, color):
    hr = int(size * 0.28)
    draw.ellipse((cx - hr, cy - int(size * 0.42) - hr, cx + hr, cy - int(size * 0.42) + hr), fill=color)
    bw = int(size * 0.62)
    bh = int(size * 0.42)
    draw.pieslice((cx - bw, cy + int(size * 0.04), cx + bw, cy + int(size * 0.04) + bh * 2), 180, 360, fill=color)


def render_mockup(elements, img_w, img_h, output_png_path, output_svg_path=None, free_texts=None):
    """Merender gambar UI digital modern resolusi tinggi (PNG) dan opsional SVG."""
    snapped = snap_layout(elements, img_w, img_h)
    free_texts = list(free_texts or [])

    # Gunakan 2x supersampling agar tepi, sudut, & ikon sangat tajam
    S = 2
    pad_x = 36 * S
    pad_top = 36 * S
    pad_bot = 36 * S
    chrome_h = 34 * S
    cw = img_w * S
    ch = img_h * S
    total_w = cw + pad_x * 2
    total_h = ch + chrome_h + pad_top + pad_bot

    # 1. Latar gradien lembut + bayangan frame browser
    out = _make_linear_gradient((total_w, total_h), (238, 242, 255), (226, 232, 240), diagonal=True)
    frame_box = (pad_x, pad_top, cw, ch + chrome_h)
    _draw_shadow(out, frame_box, radius=18 * S, offset_y=12 * S, blur=22 * S, alpha=42)

    # Bingkai browser putih
    _paste_gradient_rounded(out, frame_box, (255, 255, 255), (255, 255, 255), radius=18 * S)
    draw = ImageDraw.Draw(out)

    # Browser chrome top bar
    cx0, cy0 = pad_x, pad_top
    chrome_mask = Image.new("RGBA", (cw, chrome_h), (248, 250, 252, 255))
    out.alpha_composite(chrome_mask, (cx0, cy0))
    draw = ImageDraw.Draw(out)
    draw.line((cx0, cy0 + chrome_h, cx0 + cw, cy0 + chrome_h), fill=(226, 232, 240, 255), width=S)
    for idx, col in enumerate(((251, 113, 133), (251, 191, 36), (52, 211, 153))):
        dx = cx0 + (18 + idx * 18) * S
        dy = cy0 + chrome_h // 2
        r = 5 * S
        draw.ellipse((dx - r, dy - r, dx + r, dy + r), fill=(*col, 255))

    # URL pill di chrome bar
    uw, uh = min(360 * S, cw // 2), 20 * S
    ux = cx0 + (cw - uw) // 2
    uy = cy0 + (chrome_h - uh) // 2
    draw.rounded_rectangle((ux, uy, ux + uw, uy + uh), radius=6 * S, fill=(255, 255, 255, 255), outline=(226, 232, 240, 255), width=S)
    url_font = _load_font(11 * S)
    draw.text((ux + uw // 2, uy + uh // 2), "reuleut-ui.studio / digital-mockup", fill=(100, 116, 139, 255), font=url_font, anchor="mm")

    # Offset kanvas konten di dalam frame browser
    ox, oy = cx0, cy0 + chrome_h

    # Pasangkan teks bebas di bawah Image Card kecil (untuk caption kartu yang rapi)
    used_text_idx = set()
    card_captions = {}
    for e in snapped:
        if e["label"] != "Image / Banner" or e["bbox"]["w"] > 0.45 * img_w:
            continue
        eb = e["bbox"]
        below = []
        for idx, t in enumerate(free_texts):
            if idx in used_text_idx:
                continue
            tcx = t["x"] + t["w"] / 2.0
            dy = t["y"] - (eb["y"] + eb["h"])
            if eb["x"] - 25 <= tcx <= eb["x"] + eb["w"] + 25 and -10 <= dy <= 115:
                below.append((idx, t))
        if below:
            below.sort(key=lambda p: p[1]["y"])
            card_captions[e["id"]] = (
                below[0][1]["text"],
                " ".join(p[1]["text"] for p in below[1:]) if len(below) > 1 else ""
            )
            for p in below:
                used_text_idx.add(p[0])

    # Urutkan layer: Container -> Image/Banner -> Header -> Input/Icon/Other -> Button
    z_order = {"Container / Card": 1, "Image / Banner": 2, "Header": 3, "Input Field": 4, "Icon / Avatar": 4, "Other": 4, "Button": 5}
    ordered = sorted(snapped, key=lambda e: z_order.get(e["label"], 3))
    parent_labels = {e["id"]: e["label"] for e in snapped}
    hero_boxes = [e["bbox"] for e in snapped if e["label"] == "Image / Banner" and e["bbox"]["w"] > 0.45 * img_w]

    counters = {"card": 0, "btn": 0, "avatar": 0}
    header_done = False

    for e in ordered:
        b = e["bbox"]
        x, y, w, h = ox + b["x"] * S, oy + b["y"] * S, b["w"] * S, b["h"] * S
        lbl = e["label"]
        raw_texts = e.get("texts", []) if isinstance(e.get("texts"), list) else []

        if lbl == "Header":
            if header_done:
                continue
            header_done = True
            _draw_shadow(out, (x, y, w, h), radius=10 * S, offset_y=3 * S, blur=10 * S, alpha=16)
            _paste_gradient_rounded(out, (x, y, w, h), (255, 255, 255), (250, 251, 255), radius=10 * S)
            draw = ImageDraw.Draw(out)
            draw.rounded_rectangle((x, y, x + w, y + h), radius=10 * S, outline=(226, 232, 240, 255), width=S)

            # Brand mark + text + nav links
            brand = raw_texts[0] if raw_texts else "REULEUT"
            navs = raw_texts[1:] if len(raw_texts) > 1 else (["Home", "About", "Contact"] if not isinstance(e.get("texts"), list) else [])
            bf = _load_font(min(max(16, int(h * 0.34)), 24 * S), bold=True)
            nf = _load_font(min(max(12, int(h * 0.23)), 15 * S))
            ms = int(min(h * 0.36, 18 * S))
            mx = x + int(22 * S)
            my = y + (h - ms) // 2
            _paste_gradient_rounded(out, (mx, my, ms, ms), (79, 70, 229), (2, 132, 199), radius=4 * S)
            draw = ImageDraw.Draw(out)
            tx = mx + ms + 10 * S
            draw.text((tx, y + h // 2), brand, fill=(15, 23, 42, 255), font=bf, anchor="lm")
            tx += int(draw.textlength(brand, font=bf)) + 28 * S
            # Batas kanan nav agar tidak bertabrakan dengan tombol/input di dalam header
            nav_limit = x + int(w * 0.52)
            for nt in navs:
                tw = int(draw.textlength(nt, font=nf))
                if tx + tw > nav_limit:
                    break
                draw.text((tx, y + h // 2), nt, fill=(71, 85, 105, 255), font=nf, anchor="lm")
                tx += tw + 20 * S

        elif lbl == "Container / Card":
            _draw_shadow(out, (x, y, w, h), radius=14 * S, offset_y=4 * S, blur=12 * S, alpha=16)
            _paste_gradient_rounded(out, (x, y, w, h), (255, 255, 255), (248, 250, 252), radius=14 * S)
            draw = ImageDraw.Draw(out)
            draw.rounded_rectangle((x, y, x + w, y + h), radius=14 * S, outline=(226, 232, 240, 255), width=S)

        elif lbl == "Image / Banner":
            if b["w"] > 0.45 * img_w:
                # Hero Banner
                _draw_shadow(out, (x, y, w, h), radius=16 * S, offset_y=8 * S, blur=18 * S, alpha=38)
                _paste_gradient_rounded(out, (x, y, w, h), (67, 56, 202), (2, 132, 199), radius=16 * S)
                # Dekorasi orb lembut di dalam Hero
                orb = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                od = ImageDraw.Draw(orb)
                orad = int(min(w, h) * 0.45)
                od.ellipse((w - orad, -orad // 3, w + orad // 2, orad + orad // 4), fill=(255, 255, 255, 34))
                od.ellipse((int(w * 0.52), int(h * 0.45), int(w * 0.52) + orad, int(h * 0.45) + orad), fill=(255, 255, 255, 22))
                orb.putalpha(Image.composite(orb.split()[3], Image.new("L", (w, h), 0), _rounded_mask((w, h), 16 * S)))
                out.alpha_composite(orb, (x, y))
                draw = ImageDraw.Draw(out)
                if not isinstance(e.get("texts"), list):
                    hf = _load_font(28 * S, bold=True)
                    sf = _load_font(14 * S)
                    draw.text((x + 44 * S, y + h // 2 - 18 * S), "Product Showcase", fill=(255, 255, 255, 255), font=hf, anchor="lm")
                    draw.text((x + 44 * S, y + h // 2 + 16 * S), "Rekonstruksi visual UI modern dari sketsa wireframe.", fill=(224, 231, 255, 255), font=sf, anchor="lm")
            else:
                # Image Card
                c1, c2, fg = _CARD_PALETTES[counters["card"] % len(_CARD_PALETTES)]
                counters["card"] += 1
                _draw_shadow(out, (x, y, w, h), radius=14 * S, offset_y=5 * S, blur=12 * S, alpha=22)
                _paste_gradient_rounded(out, (x, y, w, h), (255, 255, 255), (255, 255, 255), radius=14 * S)
                cap = card_captions.get(e["id"])
                cap_h = int(h * 0.30) if (cap or not isinstance(e.get("texts"), list)) and h > 95 * S else 0
                img_area_h = max(24 * S, h - cap_h)
                _paste_gradient_rounded(out, (x, y, w, img_area_h), c1, c2, radius=14 * S)
                draw = ImageDraw.Draw(out)
                if cap_h > 0:
                    # Tutup sudut bawah area gambar agar menyatu rapi dengan caption putih
                    draw.rectangle((x, y + img_area_h - 14 * S, x + w - 1, y + img_area_h), fill=None)
                    ct_title, ct_sub = cap if cap else ("Feature Card", "Komponen visual modern")
                    tf = _load_font(13 * S, bold=True)
                    sf = _load_font(11 * S)
                    draw.text((x + 14 * S, y + img_area_h + 14 * S), _fit_text(draw, ct_title, w - 28 * S, tf), fill=(15, 23, 42, 255), font=tf, anchor="lm")
                    if ct_sub:
                        draw.text((x + 14 * S, y + img_area_h + 32 * S), _fit_text(draw, ct_sub, w - 28 * S, sf), fill=(100, 116, 139, 255), font=sf, anchor="lm")
                draw.rounded_rectangle((x, y, x + w, y + h), radius=14 * S, outline=(226, 232, 240, 255), width=S)
                _draw_image_icon(draw, x + w // 2, y + img_area_h // 2, int(min(w, img_area_h) * 0.16), (*fg, 220))

        elif lbl == "Input Field":
            is_search = (b["y"] < 0.22 * img_h and b["w"] < 0.35 * img_w) or any("search" in t.lower() for t in raw_texts)
            rad = h // 2 if is_search else min(10 * S, h // 3)
            _paste_gradient_rounded(out, (x, y, w, h), (248, 250, 252), (255, 255, 255), radius=rad)
            draw = ImageDraw.Draw(out)
            draw.rounded_rectangle((x, y, x + w, y + h), radius=rad, outline=(203, 213, 225, 255), width=max(S, int(1.5 * S)))
            ph = " ".join(raw_texts) if raw_texts else ("Search..." if is_search else "Ketik teks di sini...")
            pf = _load_font(min(max(11 * S, int(h * 0.36)), 15 * S))
            tx = x + 14 * S
            if is_search:
                _draw_search_icon(draw, x + 16 * S, y + h // 2, int(h * 0.28), (148, 163, 184, 255))
                tx = x + 32 * S
            draw.text((tx, y + h // 2), _fit_text(draw, ph, x + w - tx - 10 * S, pf), fill=(148, 163, 184, 255), font=pf, anchor="lm")

        elif lbl == "Button":
            bidx = counters["btn"]
            counters["btn"] += 1
            defaults = ["Sign In", "Sign Up", "Get Started", "Explore", "Submit"]
            txt = " ".join(raw_texts) if raw_texts else (defaults[bidx % len(defaults)] if not isinstance(e.get("texts"), list) else "Action")
            p_lbl = parent_labels.get(e.get("parent_id"))
            rad = min(10 * S, h // 3)
            if p_lbl == "Image / Banner":
                _draw_shadow(out, (x, y, w, h), radius=rad, offset_y=4 * S, blur=10 * S, alpha=35)
                _paste_gradient_rounded(out, (x, y, w, h), (255, 255, 255), (248, 250, 252), radius=rad)
                t_col = (79, 70, 229, 255)
            elif bidx % 2 == 0 and b["y"] < 0.20 * img_h:
                _paste_gradient_rounded(out, (x, y, w, h), (255, 255, 255), (248, 250, 252), radius=rad)
                draw = ImageDraw.Draw(out)
                draw.rounded_rectangle((x, y, x + w, y + h), radius=rad, outline=(203, 213, 225, 255), width=max(S, int(1.5 * S)))
                t_col = (15, 23, 42, 255)
            else:
                _draw_shadow(out, (x, y, w, h), radius=rad, offset_y=4 * S, blur=10 * S, alpha=30)
                _paste_gradient_rounded(out, (x, y, w, h), (15, 23, 42), (30, 41, 59), radius=rad)
                t_col = (255, 255, 255, 255)
            draw = ImageDraw.Draw(out)
            bf = _load_font(min(max(11 * S, int(h * 0.36)), 15 * S), bold=True)
            draw.text((x + w // 2, y + h // 2), _fit_text(draw, txt, w - 16 * S, bf), fill=t_col, font=bf, anchor="mm")

        elif lbl == "Icon / Avatar":
            bg, fg = _AVATAR_PALETTES[counters["avatar"] % len(_AVATAR_PALETTES)]
            counters["avatar"] += 1
            draw = ImageDraw.Draw(out)
            draw.ellipse((x, y, x + w, y + h), fill=(*bg, 255), outline=(255, 255, 255, 230), width=2 * S)
            _draw_avatar_icon(draw, x + w // 2, y + h // 2, int(min(w, h) * 0.38), (*fg, 255))

        else:
            draw = ImageDraw.Draw(out)
            draw.rounded_rectangle((x, y, x + w, y + h), radius=10 * S, fill=(241, 245, 249, 255), outline=(148, 163, 184, 255), width=S)

    # Render sisa teks bebas OCR dengan tipografi bersih (otomatis putih di atas Hero)
    draw = ImageDraw.Draw(out)
    for idx, t in enumerate(free_texts):
        if idx in used_text_idx:
            continue
        # Abaikan teks margin luar kertas cetakan (mis. "TITLE", "NOTES", "Grid size")
        if t["y"] < 0.04 * img_h and t["x"] < 0.25 * img_w:
            continue
        if t["y"] > 0.94 * img_h and t["x"] < 0.20 * img_w:
            continue
        tcx = t["x"] + t["w"] / 2.0
        tcy = t["y"] + t["h"] / 2.0
        on_hero = any(_point_in(tcx, tcy, hb) for hb in hero_boxes)
        fs = max(min(int(t["h"] * 0.92 * S), 42 * S), 11 * S)
        is_bold = t["h"] >= 18
        tf = _load_font(fs, bold=is_bold)
        col = (255, 255, 255, 255) if on_hero else ((15, 23, 42, 255) if is_bold else (71, 85, 105, 255))
        draw.text((ox + t["x"] * S, oy + t["y"] * S), t["text"], fill=col, font=tf, anchor="lt")

    # Downsample 2x -> 1x dengan LANCZOS untuk hasil anti-aliased super tajam
    final_img = out.convert("RGB").resize((total_w // S, total_h // S), Image.Resampling.LANCZOS)
    final_img.save(output_png_path, quality=95)

    if output_svg_path:
        _export_svg(snapped, img_w, img_h, output_svg_path, free_texts, used_text_idx, card_captions)


def _export_svg(elements, img_w, img_h, path, free_texts, used_text_idx, card_captions):
    """Ekspor vektor SVG bersih (siap buka di Figma / Illustrator / Canva)."""
    z_order = {"Container / Card": 1, "Image / Banner": 2, "Header": 3, "Input Field": 4, "Icon / Avatar": 4, "Other": 4, "Button": 5}
    ordered = sorted(elements, key=lambda e: z_order.get(e["label"], 3))
    parent_labels = {e["id"]: e["label"] for e in elements}
    hero_boxes = [e["bbox"] for e in elements if e["label"] == "Image / Banner" and e["bbox"]["w"] > 0.45 * img_w]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {img_w} {img_h}" width="{img_w}" height="{img_h}" font-family="Arial, sans-serif">',
        '  <defs>',
        '    <linearGradient id="heroGrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#4338ca"/><stop offset="100%" stop-color="#0284c7"/></linearGradient>',
        '    <linearGradient id="cardGrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#e0e7ff"/><stop offset="100%" stop-color="#cffafe"/></linearGradient>',
        '  </defs>',
        f'  <rect width="{img_w}" height="{img_h}" fill="#ffffff"/>',
    ]
    header_done = False
    for e in ordered:
        b = e["bbox"]
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        lbl = e["label"]
        raw_texts = e.get("texts", []) if isinstance(e.get("texts"), list) else []
        if lbl == "Header":
            if header_done:
                continue
            header_done = True
            brand = html.escape(raw_texts[0] if raw_texts else "REULEUT")
            parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>')
            parts.append(f'  <text x="{x + 28}" y="{y + h // 2 + 5}" font-size="16" font-weight="bold" fill="#0f172a">{brand}</text>')
        elif lbl == "Container / Card":
            parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#f8fafc" stroke="#e2e8f0"/>')
        elif lbl == "Image / Banner":
            if w > 0.45 * img_w:
                parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="url(#heroGrad)"/>')
            else:
                parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>')
                parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{int(h * 0.72)}" rx="12" fill="url(#cardGrad)"/>')
                cap = card_captions.get(e["id"])
                if cap:
                    parts.append(f'  <text x="{x + 12}" y="{y + int(h * 0.85)}" font-size="12" font-weight="bold" fill="#0f172a">{html.escape(cap[0])}</text>')
        elif lbl == "Input Field":
            ph = html.escape(" ".join(raw_texts) or "Input...")
            parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
            parts.append(f'  <text x="{x + 12}" y="{y + h // 2 + 4}" font-size="12" fill="#94a3b8">{ph}</text>')
        elif lbl == "Button":
            txt = html.escape(" ".join(raw_texts) or "Button")
            on_h = parent_labels.get(e.get("parent_id")) == "Image / Banner"
            fill, tcol = ("#ffffff", "#4f46e5") if on_h else ("#0f172a", "#ffffff")
            parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}"/>')
            parts.append(f'  <text x="{x + w // 2}" y="{y + h // 2 + 4}" text-anchor="middle" font-size="12" font-weight="bold" fill="{tcol}">{txt}</text>')
        elif lbl == "Icon / Avatar":
            parts.append(f'  <circle cx="{x + w // 2}" cy="{y + h // 2}" r="{min(w, h) // 2}" fill="#e0e7ff"/>')

    for idx, t in enumerate(free_texts):
        if idx in used_text_idx:
            continue
        on_h = any(_point_in(t["x"] + t["w"] / 2.0, t["y"] + t["h"] / 2.0, hb) for hb in hero_boxes)
        tcol = "#ffffff" if on_h else "#0f172a"
        parts.append(f'  <text x="{t["x"]}" y="{t["y"] + t["h"]}" font-size="{max(12, int(t["h"] * 0.9))}" font-weight="bold" fill="{tcol}">{html.escape(t["text"])}</text>')

    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
