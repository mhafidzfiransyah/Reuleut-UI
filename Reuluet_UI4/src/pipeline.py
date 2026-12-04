"""Pipeline tunggal REULEUT UI: dipakai oleh main.py (CLI), app.py (web), dan eval/."""
import os

import cv2

from src.preprocessing import preprocess_image
from src.detector import detect_elements
from src.classifier import classify_elements
from src.visualizer import render_and_export
from src.mockup_renderer import render_mockup
from src.ocr import extract_texts, assign_texts


def run_pipeline(input_path, output_dir="output", save_steps=True, use_ocr=True, log=None):
    """Menjalankan 4 tahap + OCR. Mengembalikan dict berisi elements, ukuran gambar, dan path output."""
    log = log or (lambda msg: None)
    os.makedirs(output_dir, exist_ok=True)

    log(f"[1/4] Membaca dan membersihkan gambar: {input_path}")
    resized, gray, cleaned_binary = preprocess_image(input_path)
    img_h, img_w = resized.shape[:2]
    if save_steps:
        cv2.imwrite(os.path.join(output_dir, "step0_input.png"), resized)
        cv2.imwrite(os.path.join(output_dir, "step1_gray.png"), gray)
        cv2.imwrite(os.path.join(output_dir, "step2_binary.png"), cleaned_binary)

    log("[2/4] Mendeteksi kontur dan menyaring noise/kontur ganda...")
    elements = detect_elements(cleaned_binary, gray=gray)

    log("[3/4] Mengklasifikasikan elemen UI menggunakan aturan geometri...")
    elements = classify_elements(elements, img_w, img_h)

    log("[4/4] OCR teks, lalu membuat visualisasi wireframe, HTML UI, dan JSON...")
    texts = extract_texts(resized) if use_ocr else None
    free_texts = assign_texts(elements, texts) if texts is not None else None

    paths = {
        "image": os.path.join(output_dir, "hasil_rekonstruksi.png"),
        "json": os.path.join(output_dir, "layout_data.json"),
        "html": os.path.join(output_dir, "hasil_ui.html"),
        "mockup_png": os.path.join(output_dir, "hasil_mockup.png"),
        "mockup_svg": os.path.join(output_dir, "hasil_mockup.svg"),
    }
    render_and_export(elements, img_w, img_h, paths["image"], paths["json"], paths["html"], free_texts)
    render_mockup(elements, img_w, img_h, paths["mockup_png"], paths["mockup_svg"], free_texts)
    return {"elements": elements, "free_texts": free_texts or [], "width": img_w, "height": img_h, "paths": paths}
