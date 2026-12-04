import cv2
import numpy as np


def preprocess_image(image_path, target_width=1000):
    """
    Tahap 1: Membaca foto sketsa dan mengubahnya menjadi citra biner (hitam-putih)
    yang bersih untuk memisahkan garis tinta dari kertas.
    """
    # 1. Baca gambar dari file
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan atau gagal dibaca: {image_path}")

    # 2. Samakan ukuran lebar gambar ke 1000 px (agar ukuran parameter konsisten)
    orig_h, orig_w = image.shape[:2]
    scale = target_width / orig_w
    target_height = int(orig_h * scale)
    resized = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)

    # 3. Ubah gambar berwarna (BGR) menjadi abu-abu (Grayscale)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 4. Haluskan gambar sedikit dengan Gaussian Blur untuk mengurangi bintik kertas
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 5. Pisahkan tinta (putih) dari kertas (hitam) memakai Adaptive Threshold
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=18
    )

    # 6. Opening 2x2 buang titik grid/bintik kertas, lalu Closing 5x5 menambal celah sketsa tangan
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cleaned_binary = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    return resized, gray, cleaned_binary





