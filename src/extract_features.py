from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def extract_single_image_features(img_bgr: np.ndarray, size: tuple[int, int] = (32, 32)) -> dict[str, float]:
    """Ekstrak fitur numerik statistik warna & intensitas dari satu crop slot parkir."""
    resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)

    # Kanal BGR (0..255)
    b_mean, g_mean, r_mean = resized.mean(axis=(0, 1))
    b_std, g_std, r_std = resized.std(axis=(0, 1))

    # Kanal HSV untuk menangkap kecerahan (V) & saturasi (S)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    _, s_mean, v_mean = hsv.mean(axis=(0, 1))
    _, s_std, v_std = hsv.std(axis=(0, 1))

    # Grayscale untuk intensitas & variasi kontras lokal
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_mean = float(gray.mean())
    gray_std = float(gray.std())

    return {
        "r_mean": float(r_mean),
        "g_mean": float(g_mean),
        "b_mean": float(b_mean),
        "r_std": float(r_std),
        "g_std": float(g_std),
        "b_std": float(b_std),
        "s_mean": float(s_mean),
        "v_mean": float(v_mean),
        "s_std": float(s_std),
        "v_std": float(v_std),
        "gray_mean": gray_mean,
        "gray_std": gray_std,
    }


def build_features_dataset(
    data_dir: Path,
    output_csv: Path,
    classes: tuple[str, str] = ("empty", "not_empty"),
    size: tuple[int, int] = (32, 32),
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for class_name in classes:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
                continue

            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                continue

            feat = extract_single_image_features(img, size=size)
            # Seragamkan label sesuai kesepakatan ("empty" vs "not empty")
            feat["label"] = "not empty" if class_name == "not_empty" else class_name
            feat["filename"] = img_path.name
            rows.append(feat)

    if not rows:
        raise ValueError(f"Tidak ada gambar valid yang berhasil diproses dari: {data_dir}")

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    # Sesuaikan path folder sumber crop jika diletakkan di lokasi lain
    # Contoh struktur folder: data/raw/clf-data/empty dan data/raw/clf-data/not_empty
    candidate_dirs = [
        Path("data/raw/clf-data/clf-data"),
        Path("data/raw/clf-data"),
        Path("data/raw"),
    ]
    source_dir = next((p for p in candidate_dirs if (p / "empty").exists() and (p / "not_empty").exists()), None)

    if source_dir is None:
        raise FileNotFoundError(
            "Folder 'empty' dan 'not_empty' belum ditemukan. "
            "Pastikan dataset diletakkan di bawah folder data/ (misalnya data/raw/clf-data/)."
        )

    out_path = Path("data/processed/features.csv")
    df_out = build_features_dataset(data_dir=source_dir, output_csv=out_path)
    print(f"Berhasil menyimpan {len(df_out)} baris fitur ke: {out_path}")
    print("Distribusi label:")
    print(df_out["label"].value_counts())

