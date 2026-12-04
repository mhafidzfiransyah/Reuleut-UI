import os, collections
from src.pipeline import run_pipeline
for fn in sorted(os.listdir("input")):
    p = os.path.join("input", fn)
    if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        continue
    n = os.path.splitext(fn)[0].replace(" ", "_")[:20]
    d = os.path.join("eval", n)
    try:
        r = run_pipeline(p, d, save_steps=False)
        # nama file lama dipertahankan agar metrics.py / cmp.py tetap bekerja
        for new, old in (("hasil_rekonstruksi.png", "recon.png"), ("layout_data.json", "l.json"), ("hasil_ui.html", "ui.html")):
            os.replace(os.path.join(d, new), os.path.join(d, old))
        import cv2, shutil
        cv2.imwrite(os.path.join(d, "input_resized.png"),
                    cv2.resize(cv2.imread(p), (r["width"], r["height"]), interpolation=cv2.INTER_AREA))
        print(n, (r["width"], r["height"]), len(r["elements"]), dict(collections.Counter(e["label"] for e in r["elements"])))
    except Exception as e:
        print(n, "ERR", repr(e))
