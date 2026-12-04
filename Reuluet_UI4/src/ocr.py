"""Tahap OCR (opsional): membaca teks pada sketsa dan memetakannya ke elemen UI.

Memakai rapidocr-onnxruntime. Jika paket tidak terpasang, extract_texts() mengembalikan None
dan program tetap berjalan dengan teks placeholder seperti sebelumnya.
"""
_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def extract_texts(image_bgr, min_conf=0.6):
    """Mengembalikan list teks [{text, x, y, w, h, conf}] (koordinat piksel gambar), atau None bila OCR tidak tersedia."""
    try:
        result, _ = _get_engine()(image_bgr)
    except Exception as e:  # paket tidak ada / gagal inisialisasi
        print(f"[OCR dilewati] {type(e).__name__}: {e}")
        return None

    texts = []
    for box, text, conf in (result or []):
        conf = float(conf)
        text = str(text).strip()
        if conf < min_conf or not text:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x, y = int(min(xs)), int(min(ys))
        texts.append({"text": correct_text(text), "raw": text, "x": x, "y": y,
                      "w": int(max(xs)) - x, "h": int(max(ys)) - y,
                      "conf": round(conf, 2)})
    return texts


_VOCAB = [
    "Logo", "Home", "About", "Contact", "Product", "Products", "Description", "Section", "Title", "Blog",
    "Search", "Welcome", "Services", "Pricing", "Support", "Event", "Events", "Item", "Category", "Image",
    "Login", "Signup", "Submit", "Quick", "Links", "Announcements", "Account", "Cart", "Menu", "Footer",
    "Header", "Button", "Explore", "Started", "Browser", "Site", "Default", "Coming", "Soon",
]
_VOCAB_LOWER = {w.lower(): w for w in _VOCAB}


def correct_text(text):
    """Koreksi ejaan ringan: kata mirip kosakata UI umum (kemiripan >= 0.75) diganti. Kata lain dibiarkan."""
    import difflib
    out = []
    for word in text.split(" "):
        core = word.strip(".,:;!?")
        low = core.lower()
        if len(core) >= 4 and low not in _VOCAB_LOWER:
            m = difflib.get_close_matches(low, list(_VOCAB_LOWER), n=1, cutoff=0.75)
            if m:
                fixed = _VOCAB_LOWER[m[0]]
                if core.isupper():
                    fixed = fixed.upper()
                elif core[:1].islower():
                    fixed = fixed.lower()
                word = word.replace(core, fixed)
        out.append(word)
    return " ".join(out)


_HOLDERS = ("Button", "Input Field", "Header")


def assign_texts(elements, texts):
    """Teks yang pusatnya berada di dalam Button / Input / Header dimasukkan ke elemen terkecil tersebut
    (elem['texts'], urut kiri-ke-kanan). Sisanya dikembalikan sebagai teks bebas (judul, caption, dll.)."""
    for e in elements:
        e["texts"] = []
    free = []
    for t in texts:
        cx, cy = t["x"] + t["w"] / 2, t["y"] + t["h"] / 2
        best, best_area = None, float("inf")
        for e in elements:
            if e["label"] not in _HOLDERS:
                continue
            b = e["bbox"]
            if b["x"] <= cx <= b["x"] + b["w"] and b["y"] <= cy <= b["y"] + b["h"]:
                area = b["w"] * b["h"]
                if area < best_area:
                    best, best_area = e, area
        if best is None:
            free.append(t)
        else:
            best["texts"].append(t)
    for e in elements:
        e["texts"] = [t["text"] for t in sorted(e["texts"], key=lambda t: (t["x"]))]
    return free
