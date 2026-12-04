import html
import json
import cv2
import numpy as np

# Warna BGR (Blue, Green, Red) untuk visualisasi wireframe OpenCV
LABEL_COLORS = {
    "Container / Card": (128, 128, 128),  # Abu-abu
    "Header": (0, 140, 255),              # Oranye
    "Image / Banner": (200, 120, 0),      # Biru tua
    "Input Field": (0, 170, 0),           # Hijau
    "Button": (220, 80, 50),              # Biru
    "Icon / Avatar": (180, 0, 180),       # Ungu
    "Other": (0, 0, 220),                 # Merah
}

# Variasi palet gradien pastel modern untuk kartu gambar agar tidak monoton
_CARD_THEMES = [
    ("linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 50%, #dbeafe 100%)", "#4338ca"),
    ("linear-gradient(135deg, #cffafe 0%, #bae6fd 50%, #e0f2fe 100%)", "#0369a1"),
    ("linear-gradient(135deg, #ede9fe 0%, #ddd6fe 50%, #fce7f3 100%)", "#6d28d9"),
    ("linear-gradient(135deg, #d1fae5 0%, #a7f3d0 50%, #cffafe 100%)", "#047857"),
    ("linear-gradient(135deg, #fef3c7 0%, #fde68a 50%, #ffedd5 100%)", "#b45309"),
]

# Variasi warna avatar/ikon
_AVATAR_THEMES = [
    ("#e0e7ff", "#4f46e5"),
    ("#dcfce7", "#15803d"),
    ("#fce7f3", "#be185d"),
    ("#e0f2fe", "#0369a1"),
]


def _is_point_in_box(px, py, bbox):
    return bbox["x"] <= px <= bbox["x"] + bbox["w"] and bbox["y"] <= py <= bbox["y"] + bbox["h"]


def _build_html_element(elem, img_w, img_h, counters, parent_labels):
    """Mengubah 1 elemen UI terdeteksi menjadi tag HTML/CSS modern sesuai posisinya."""
    x = elem["bbox"]["x"]
    y = elem["bbox"]["y"]
    w = elem["bbox"]["w"]
    h = elem["bbox"]["h"]
    label = elem["label"]

    # Konversi koordinat piksel ke persentase agar responsif di layar browser
    left = (x / img_w) * 100
    top = (y / img_h) * 100
    width = (w / img_w) * 100
    height = (h / img_h) * 100
    style_pos = f"left: {left:.2f}%; top: {top:.2f}%; width: {width:.2f}%; height: {height:.2f}%;"

    ocr_mode = isinstance(elem.get("texts"), list)
    raw_texts = elem.get("texts", []) if ocr_mode else []
    esc_texts = [html.escape(t) for t in raw_texts]

    if label == "Header":
        if ocr_mode and esc_texts:
            brand = f'{esc_texts[0]}<span class="dot">.</span>'
            nav = "\n                ".join(f'<a href="#">{t}</a>' for t in esc_texts[1:])
        else:
            brand = 'REULEUT<span class="dot">.</span>'
            nav = '<a href="#">Home</a><a href="#">Product</a><a href="#">About</a><a href="#">Contact</a>'
        return f'''
        <header class="ui-header" style="{style_pos}">
            <div class="brand"><span class="brand-mark"></span>{brand}</div>
            <nav class="nav-links">
                {nav}
            </nav>
        </header>'''

    if label == "Container / Card":
        return f'        <section class="ui-container" style="{style_pos}"></section>'

    if label == "Image / Banner":
        # Bedakan antara Hero Banner besar vs Card gambar biasa
        if w > 0.45 * img_w:
            hero_inner = "" if ocr_mode else (
                '<div class="hero-content">'
                '<span class="hero-pill">✨ Featured Showcase</span>'
                '<h1>Product Showcase</h1>'
                '<p>Antarmuka modern hasil rekonstruksi otomatis dari sketsa wireframe.</p>'
                '</div>'
            )
            return f'''
        <div class="ui-hero" style="{style_pos}">
            <div class="hero-orb orb-1"></div>
            <div class="hero-orb orb-2"></div>
            {hero_inner}
        </div>'''
        else:
            idx = counters["card"]
            counters["card"] += 1
            bg, fg = _CARD_THEMES[idx % len(_CARD_THEMES)]
            caption = "" if ocr_mode else (
                '<div class="card-caption"><strong>Feature Card</strong>'
                '<span>Deskripsi singkat komponen</span></div>'
            )
            return f'''
        <div class="ui-image-card" style="{style_pos}">
            <div class="img-graphic" style="background: {bg}; color: {fg};">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="3" width="18" height="18" rx="3"/>
                    <circle cx="8.5" cy="8.5" r="1.5"/>
                    <path d="M21 15l-5-5L5 21"/>
                </svg>
            </div>
            {caption}
        </div>'''

    if label == "Input Field":
        is_search = (y < 0.22 * img_h and w < 0.35 * img_w) or any("search" in t.lower() for t in raw_texts)
        placeholder = html.escape(" ".join(raw_texts)) if raw_texts else ("Search..." if is_search else "Ketik teks di sini...")
        if is_search:
            return f'''
        <div class="ui-input-wrap is-search" style="{style_pos}">
            <svg class="input-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>
            </svg>
            <input type="text" class="ui-input-inner" placeholder="{placeholder}" />
        </div>'''
        return f'        <input type="text" class="ui-input" style="{style_pos}" placeholder="{placeholder}" />'

    if label == "Button":
        btn_idx = counters["btn"]
        counters["btn"] += 1
        btn_defaults = ["Sign In", "Sign Up", "Get Started", "Explore", "Learn More"]
        text = " ".join(esc_texts) if esc_texts else btn_defaults[btn_idx % len(btn_defaults)]
        parent_label = parent_labels.get(elem.get("parent_id"))
        if parent_label == "Image / Banner":
            btn_class = "ui-button on-hero"
        elif btn_idx % 2 == 0 and y < 0.20 * img_h:
            btn_class = "ui-button secondary"
        else:
            btn_class = "ui-button"
        return f'        <button class="{btn_class}" style="{style_pos}">{text}</button>'

    if label == "Icon / Avatar":
        av_idx = counters["avatar"]
        counters["avatar"] += 1
        bg, fg = _AVATAR_THEMES[av_idx % len(_AVATAR_THEMES)]
        return f'''
        <div class="ui-avatar" style="{style_pos} background: {bg}; color: {fg};">
            <svg viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 12c2.7 0 4.8-2.1 4.8-4.8S14.7 2.4 12 2.4 7.2 4.5 7.2 7.2 9.3 12 12 12zm0 2.4c-3.2 0-9.6 1.6-9.6 4.8v2.4h19.2v-2.4c0-3.2-6.4-4.8-9.6-4.8z"/>
            </svg>
        </div>'''

    return f'        <div class="ui-other" style="{style_pos}">Component #{elem["id"]}</div>'


def export_html_ui(elements, img_w, img_h, output_html_path, free_texts=None):
    """Menghasilkan file halaman web HTML/CSS modern yang cantik dari elemen yang terdeteksi."""
    # Urutkan layer: Container & Banner di belakang, Header/Button/Input di depan
    z_priority = {
        "Container / Card": 1,
        "Image / Banner": 2,
        "Header": 3,
        "Input Field": 4,
        "Icon / Avatar": 4,
        "Button": 5,
        "Other": 4,
    }
    sorted_elems = sorted(elements, key=lambda e: z_priority.get(e["label"], 3))

    # Kumpulkan kotak Hero agar teks bebas di atasnya otomatis berwarna putih kontras
    hero_boxes = [
        e["bbox"] for e in elements
        if e["label"] == "Image / Banner" and e["bbox"]["w"] > 0.45 * img_w
    ]

    parent_labels = {e["id"]: e["label"] for e in elements}
    html_parts = []
    counters = {"btn": 0, "card": 0, "avatar": 0}
    header_rendered = False
    for elem in sorted_elems:
        # Hindari merender 2 Header bertumpuk di bagian paling atas
        if elem["label"] == "Header":
            if header_rendered:
                continue
            header_rendered = True
        html_parts.append(_build_html_element(elem, img_w, img_h, counters, parent_labels))

    # Teks bebas hasil OCR (judul, caption, dsb.) dengan hierarki tipografi & kontras otomatis
    for t in (free_texts or []):
        fs = max(min(t["h"] / img_w * 100 * 0.85, 4.8), 0.9)
        cx, cy = t["x"] + t["w"] / 2.0, t["y"] + t["h"] / 2.0
        on_hero = any(_is_point_in_box(cx, cy, hb) for hb in hero_boxes)
        if fs >= 2.2:
            tier = "is-heading"
        elif fs >= 1.45:
            tier = "is-subheading"
        else:
            tier = "is-caption"
        cls = f"ui-text {tier}" + (" on-hero" if on_hero else "")
        html_parts.append(
            f'        <div class="{cls}" contenteditable="true" spellcheck="false" '
            f'style="left: {t["x"] / img_w * 100:.2f}%; top: {t["y"] / img_h * 100:.2f}%; '
            f'font-size: {fs:.2f}cqw;">{html.escape(t["text"])}</div>'
        )

    elements_html = "\n".join(html_parts)
    aspect_ratio_css = f"{img_w} / {img_h}"
    total_count = len(elements)

    html_template = f'''<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>REULEUT UI — Generated Interface</title>
    <style>
        :root {{
            --page-bg: radial-gradient(circle at 15% 15%, #e0e7ff 0%, #f1f5f9 45%, #e2e8f0 100%);
            --canvas-bg: #ffffff;
            --surface: #f8fafc;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --text-muted: #64748b;
            --border: rgba(148, 163, 184, 0.28);
            --accent: #4f46e5;
            --accent-hover: #4338ca;
            --hero-bg: linear-gradient(135deg, #4338ca 0%, #4f46e5 45%, #0284c7 100%);
            --btn-bg: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            --btn-hover: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        }}
        [data-theme="emerald"] {{
            --accent: #059669;
            --accent-hover: #047857;
            --hero-bg: linear-gradient(135deg, #065f46 0%, #059669 50%, #0d9488 100%);
            --btn-bg: linear-gradient(135deg, #064e3b 0%, #059669 100%);
            --btn-hover: linear-gradient(135deg, #047857 0%, #10b981 100%);
        }}
        [data-theme="sunset"] {{
            --accent: #e11d48;
            --accent-hover: #be123c;
            --hero-bg: linear-gradient(135deg, #9f1239 0%, #e11d48 50%, #f97316 100%);
            --btn-bg: linear-gradient(135deg, #881337 0%, #e11d48 100%);
            --btn-hover: linear-gradient(135deg, #be123c 0%, #fb7185 100%);
        }}
        [data-theme="dark"] {{
            --page-bg: radial-gradient(circle at 20% 10%, #1e1b4b 0%, #0f172a 55%, #020617 100%);
            --canvas-bg: #0f172a;
            --surface: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --border: rgba(148, 163, 184, 0.22);
            --accent: #818cf8;
            --accent-hover: #6366f1;
            --hero-bg: linear-gradient(135deg, #312e81 0%, #4f46e5 55%, #0369a1 100%);
            --btn-bg: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            --btn-hover: linear-gradient(135deg, #818cf8 0%, #6366f1 100%);
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
        }}
        body {{
            background: var(--page-bg);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 24px 20px 40px;
            transition: background 0.3s ease;
        }}

        /* Toolbar kontrol di atas mockup */
        .studio-bar {{
            width: 100%;
            max-width: 1060px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: rgba(15, 23, 42, 0.88);
            backdrop-filter: blur(12px);
            color: #f8fafc;
            padding: 10px 18px;
            border-radius: 14px;
            margin-bottom: 18px;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .studio-title {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 0.2px;
        }}
        .studio-pill {{
            background: rgba(99, 102, 241, 0.28);
            color: #c7d2fe;
            border: 1px solid rgba(129, 140, 248, 0.35);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
        }}
        .studio-controls {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .theme-dot {{
            width: 20px;
            height: 20px;
            border-radius: 50%;
            border: 2px solid rgba(255, 255, 255, 0.35);
            cursor: pointer;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .theme-dot:hover, .theme-dot.active {{
            transform: scale(1.15);
            border-color: #ffffff;
        }}
        .studio-hint {{
            font-size: 11px;
            color: #94a3b8;
            margin-left: 6px;
        }}

        /* Bingkai browser mockup */
        .browser-frame {{
            width: 100%;
            max-width: 1060px;
            background: var(--canvas-bg);
            border-radius: 18px;
            box-shadow: 0 28px 70px rgba(15, 23, 42, 0.18), 0 4px 16px rgba(15, 23, 42, 0.06);
            border: 1px solid var(--border);
            overflow: hidden;
            transition: background 0.3s ease;
        }}
        .browser-chrome {{
            height: 36px;
            background: var(--surface);
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            padding: 0 14px;
            gap: 12px;
        }}
        .traffic-lights {{
            display: flex;
            gap: 6px;
        }}
        .traffic-lights span {{
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }}
        .tl-red {{ background: #fb7185; }}
        .tl-yellow {{ background: #fbbf24; }}
        .tl-green {{ background: #34d399; }}
        .chrome-url {{
            flex: 1;
            max-width: 420px;
            margin: 0 auto;
            background: var(--canvas-bg);
            border: 1px solid var(--border);
            border-radius: 7px;
            padding: 3px 12px;
            font-size: 11px;
            color: var(--text-muted);
            text-align: center;
        }}

        .app-canvas {{
            position: relative;
            width: 100%;
            aspect-ratio: {aspect_ratio_css};
            background: var(--canvas-bg);
            overflow: hidden;
            container-type: inline-size;
            transition: background 0.3s ease;
        }}

        /* Komponen UI */
        .ui-container {{
            position: absolute;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            transition: box-shadow 0.2s ease, transform 0.2s ease;
        }}
        .ui-container:hover {{
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
        }}

        .ui-header {{
            position: absolute;
            background: var(--canvas-bg);
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            padding: 0 2.8%;
            gap: 2.8%;
            z-index: 3;
        }}
        .brand {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-weight: 800;
            font-size: clamp(13px, 1.9cqw, 22px);
            color: var(--text-primary);
            letter-spacing: -0.02em;
            white-space: nowrap;
        }}
        .brand-mark {{
            width: 0.55em;
            height: 0.55em;
            border-radius: 30%;
            background: var(--hero-bg);
            display: inline-block;
            flex-shrink: 0;
        }}
        .brand .dot {{ color: var(--accent); }}
        .nav-links {{
            display: flex;
            align-items: center;
            gap: 0.5cqw;
            overflow: hidden;
        }}
        .nav-links a {{
            text-decoration: none;
            color: var(--text-secondary);
            font-size: clamp(11px, 1.25cqw, 14px);
            font-weight: 500;
            padding: 5px 10px;
            border-radius: 8px;
            white-space: nowrap;
            transition: color 0.15s ease, background 0.15s ease;
        }}
        .nav-links a:hover {{
            color: var(--accent);
            background: rgba(99, 102, 241, 0.09);
        }}

        .ui-hero {{
            position: absolute;
            background: var(--hero-bg);
            color: #ffffff;
            border-radius: 14px;
            display: flex;
            align-items: center;
            padding: 0 8%;
            overflow: hidden;
            box-shadow: 0 16px 36px rgba(79, 70, 229, 0.24);
            z-index: 2;
        }}
        .hero-orb {{
            position: absolute;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,0.22) 0%, rgba(255,255,255,0) 70%);
            pointer-events: none;
        }}
        .hero-orb.orb-1 {{ width: 42%; aspect-ratio: 1; right: -8%; top: -28%; }}
        .hero-orb.orb-2 {{ width: 32%; aspect-ratio: 1; left: 52%; bottom: -38%; opacity: 0.7; }}
        .hero-content {{ position: relative; max-width: 58%; z-index: 1; }}
        .hero-pill {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.28);
            backdrop-filter: blur(6px);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: clamp(10px, 1.05cqw, 12px);
            font-weight: 600;
            margin-bottom: 10px;
        }}
        .hero-content h1 {{
            font-size: clamp(18px, 3cqw, 36px);
            font-weight: 800;
            letter-spacing: -0.02em;
            margin-bottom: 8px;
        }}
        .hero-content p {{
            font-size: clamp(11px, 1.3cqw, 15px);
            opacity: 0.92;
            line-height: 1.55;
        }}

        .ui-image-card {{
            position: absolute;
            background: var(--canvas-bg);
            border-radius: 14px;
            border: 1px solid var(--border);
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            z-index: 2;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .ui-image-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 16px 32px rgba(15, 23, 42, 0.12);
        }}
        .img-graphic {{
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
        }}
        .img-graphic::after {{
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 80% 20%, rgba(255,255,255,0.45), transparent 55%);
            pointer-events: none;
        }}
        .img-graphic svg {{
            width: 26%;
            max-width: 44px;
            min-width: 22px;
            height: auto;
            opacity: 0.78;
        }}
        .card-caption {{
            padding: 10px 14px;
            background: var(--canvas-bg);
            display: flex;
            flex-direction: column;
            gap: 2px;
            border-top: 1px solid var(--border);
        }}
        .card-caption strong {{ font-size: clamp(11px, 1.2cqw, 14px); color: var(--text-primary); }}
        .card-caption span {{ font-size: clamp(10px, 1cqw, 12px); color: var(--text-muted); }}

        .ui-input {{
            position: absolute;
            background: var(--surface);
            border: 1.5px solid var(--border);
            border-radius: 10px;
            padding: 0 14px;
            font-size: clamp(11px, 1.2cqw, 14px);
            color: var(--text-primary);
            outline: none;
            z-index: 4;
            transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
        }}
        .ui-input::placeholder {{ color: var(--text-muted); }}
        .ui-input:focus {{
            background: var(--canvas-bg);
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.16);
        }}
        .ui-input-wrap.is-search {{
            position: absolute;
            display: flex;
            align-items: center;
            background: var(--surface);
            border: 1.5px solid var(--border);
            border-radius: 999px;
            padding: 0 10px;
            gap: 6px;
            z-index: 4;
            transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
        }}
        .ui-input-wrap.is-search:focus-within {{
            background: var(--canvas-bg);
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.16);
        }}
        .input-icon {{
            width: 14px;
            height: 14px;
            color: var(--text-muted);
            flex-shrink: 0;
        }}
        .ui-input-inner {{
            border: none;
            background: transparent;
            outline: none;
            width: 100%;
            height: 100%;
            font-size: clamp(10px, 1.1cqw, 13px);
            color: var(--text-primary);
        }}
        .ui-input-inner::placeholder {{ color: var(--text-muted); }}

        .ui-button {{
            position: absolute;
            background: var(--btn-bg);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0 10px;
            font-size: clamp(10px, 1.15cqw, 14px);
            font-weight: 600;
            letter-spacing: 0.01em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            cursor: pointer;
            z-index: 5;
            box-shadow: 0 6px 14px rgba(15, 23, 42, 0.16);
            transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
        }}
        .ui-button:hover {{
            background: var(--btn-hover);
            transform: translateY(-1.5px);
            box-shadow: 0 10px 20px rgba(15, 23, 42, 0.22);
        }}
        .ui-button:active {{ transform: translateY(0); }}
        .ui-button.secondary {{
            background: var(--canvas-bg);
            color: var(--text-primary);
            border: 1.5px solid var(--border);
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        }}
        .ui-button.secondary:hover {{
            background: var(--surface);
            border-color: var(--accent);
            color: var(--accent);
        }}
        .ui-button.on-hero {{
            background: #ffffff;
            color: var(--accent);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.22);
        }}
        .ui-button.on-hero:hover {{
            background: #f8fafc;
            transform: translateY(-2px);
        }}

        .ui-avatar {{
            position: absolute;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 1.1%;
            z-index: 4;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
            border: 2px solid rgba(255, 255, 255, 0.85);
            transition: transform 0.2s ease;
        }}
        .ui-avatar:hover {{ transform: scale(1.08); }}
        .ui-avatar svg {{ width: 65%; height: 65%; }}

        .ui-other {{
            position: absolute;
            background: var(--surface);
            border: 1.5px dashed var(--border);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 12px;
            color: var(--text-muted);
            z-index: 4;
        }}

        /* Tipografi teks hasil OCR */
        .ui-text {{
            position: absolute;
            white-space: nowrap;
            line-height: 1.15;
            z-index: 6;
            border-radius: 4px;
            outline: none;
            transition: background 0.15s ease;
        }}
        .ui-text:focus {{
            background: rgba(99, 102, 241, 0.14);
            padding: 0 4px;
        }}
        .ui-text.is-heading {{
            font-weight: 800;
            letter-spacing: -0.025em;
            color: var(--text-primary);
        }}
        .ui-text.is-subheading {{
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--text-primary);
        }}
        .ui-text.is-caption {{
            font-weight: 400;
            color: var(--text-muted);
        }}
        .ui-text.on-hero {{
            color: #ffffff;
            text-shadow: 0 2px 10px rgba(15, 23, 42, 0.22);
        }}
        .ui-text.on-hero.is-caption, .ui-text.on-hero.is-subheading {{
            color: rgba(255, 255, 255, 0.92);
        }}
    </style>
</head>
<body>
    <div class="studio-bar">
        <div class="studio-title">
            <span>REULEUT UI</span>
            <span class="studio-pill">{total_count} Komponen Terdeteksi</span>
        </div>
        <div class="studio-controls">
            <button class="theme-dot active" title="Indigo Modern" style="background: linear-gradient(135deg,#4f46e5,#0ea5e9);" onclick="setTheme('default', this)"></button>
            <button class="theme-dot" title="Emerald Fresh" style="background: linear-gradient(135deg,#059669,#14b8a6);" onclick="setTheme('emerald', this)"></button>
            <button class="theme-dot" title="Sunset Warm" style="background: linear-gradient(135deg,#e11d48,#f97316);" onclick="setTheme('sunset', this)"></button>
            <button class="theme-dot" title="Dark Mode" style="background: linear-gradient(135deg,#0f172a,#4f46e5);" onclick="setTheme('dark', this)"></button>
            <span class="studio-hint">Klik teks untuk mengedit langsung</span>
        </div>
    </div>

    <div class="browser-frame">
        <div class="browser-chrome">
            <div class="traffic-lights">
                <span class="tl-red"></span>
                <span class="tl-yellow"></span>
                <span class="tl-green"></span>
            </div>
            <div class="chrome-url">reuleut-ui.preview / generated-interface</div>
        </div>
        <div class="app-canvas">
{elements_html}
        </div>
    </div>

    <script>
        function setTheme(name, btn) {{
            if (name === 'default') {{
                document.documentElement.removeAttribute('data-theme');
            }} else {{
                document.documentElement.setAttribute('data-theme', name);
            }}
            document.querySelectorAll('.theme-dot').forEach(el => el.classList.remove('active'));
            btn.classList.add('active');
        }}
    </script>
</body>
</html>'''

    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_template)


def render_and_export(elements, img_width, img_height, output_img_path, output_json_path, output_html_path,
                      free_texts=None):
    """
    Tahap 4:
    1. Menggambar ulang kotak deteksi wireframe ke PNG
    2. Menyimpan data koordinat & hierarki ke JSON
    3. Menghasilkan tampilan UI modern siap pakai dalam format HTML/CSS
    """
    # 1. Gambar wireframe hasil deteksi di kanvas putih
    canvas = np.full((img_height, img_width, 3), 255, dtype=np.uint8)
    for elem in elements:
        x = elem["bbox"]["x"]
        y = elem["bbox"]["y"]
        w = elem["bbox"]["w"]
        h = elem["bbox"]["h"]
        label = elem["label"]
        elem_id = elem["id"]
        color = LABEL_COLORS.get(label, (0, 0, 0))

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        text = f"#{elem_id} {label}"
        text_y = y - 8 if y > 25 else y + 20
        cv2.putText(canvas, text, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.imwrite(output_img_path, canvas)

    # 2. Simpan data ke JSON
    output_data = {
        "project": "REULEUT UI",
        "image_size": {"width": img_width, "height": img_height},
        "total_elements": len(elements),
        "elements": elements,
        "free_texts": free_texts or []
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    # 3. Hasilkan halaman web UI jadi (HTML/CSS)
    export_html_ui(elements, img_width, img_height, output_html_path, free_texts)
