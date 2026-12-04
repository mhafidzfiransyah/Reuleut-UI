import os
import sys

from src.pipeline import run_pipeline


def find_input_image():
    """Mencari otomatis file gambar pertama di folder input/ jika tidak diberi argumen."""
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:])  # Gabungkan argumen jika nama file mengandung spasi

    input_dir = "input"
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    if os.path.exists(input_dir):
        for filename in sorted(os.listdir(input_dir)):
            if filename.lower().endswith(valid_ext):
                return os.path.join(input_dir, filename)

    raise FileNotFoundError("Tidak ada file gambar (.jpg/.png) di dalam folder 'input/'.")


def main():
    # Otomatis ambil gambar dari folder input/
    input_path = find_input_image()
    result = run_pipeline(input_path, "output", log=print)
    elements = result["elements"]

    print("\n--- SELESAI! ---")
    print(f"Total elemen terdeteksi: {len(elements)}")
    for elem in elements:
        print(f"  - #{elem['id']} {elem['label']} (Parent: {elem['parent_id']}, AR: {elem['aspect_ratio']})")
    print(f"\nHasil gambar digital modern: '{result['paths']['mockup_png']}' & '{result['paths']['mockup_svg']}'")


if __name__ == "__main__":
    main()
