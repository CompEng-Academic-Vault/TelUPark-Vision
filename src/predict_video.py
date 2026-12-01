import argparse
import json
from pathlib import Path
import cv2
import joblib
import numpy as np

FEATURE_COLS = [
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "s_mean",
    "v_mean",
    "s_std",
    "v_std",
    "gray_mean",
    "gray_std",
]


def extract_crop_features(img_bgr: np.ndarray, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Ekstrak 12 fitur identik dengan extract_features.py."""
    resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)

    b_mean, g_mean, r_mean = resized.mean(axis=(0, 1))
    b_std, g_std, r_std = resized.std(axis=(0, 1))

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    _, s_mean, v_mean = hsv.mean(axis=(0, 1))
    _, s_std, v_std = hsv.std(axis=(0, 1))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_mean = float(gray.mean())
    gray_std = float(gray.std())

    return np.array(
        [
            float(r_mean),
            float(g_mean),
            float(b_mean),
            float(r_std),
            float(g_std),
            float(b_std),
            float(s_mean),
            float(v_mean),
            float(s_std),
            float(v_std),
            gray_mean,
            gray_std,
        ],
        dtype=np.float64,
    )


def load_or_generate_slots(slots_json: Path | None, frame_w: int, frame_h: int) -> list[dict]:
    """Muat koordinat polygon slot dari JSON atau buat grid contoh jika belum ada."""
    if slots_json is not None and slots_json.exists():
        data = json.loads(slots_json.read_text(encoding="utf-8"))
        slots = data.get("slots", data) if isinstance(data, dict) else data
        if not slots:
            raise ValueError(f"File slot kosong atau format tidak sesuai: {slots_json}")
        return slots

    # Fallback grid sederhana (2 baris x 5 kolom di area tengah-bawah) untuk uji awal
    cols, rows = 5, 2
    margin_x = int(frame_w * 0.1)
    top_y = int(frame_h * 0.45)
    slot_w = int((frame_w - 2 * margin_x) / cols)
    slot_h = int((frame_h * 0.40) / rows)

    fallback_slots: list[dict] = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
            x1 = margin_x + c * slot_w + 4
            y1 = top_y + r * slot_h + 4
            x2 = x1 + slot_w - 8
            y2 = y1 + slot_h - 8
            fallback_slots.append(
                {
                    "id": f"S{idx}",
                    "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                }
            )
            idx += 1
    return fallback_slots


def crop_polygon(frame: np.ndarray, points: list[list[int]]) -> np.ndarray | None:
    """Ambil bounding box dari polygon slot dan mask bagian luar polygon."""
    pts = np.array(points, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    if w <= 2 or h <= 2:
        return None

    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(fw, x + w), min(fh, y + h)
    if x2 <= x1 or y2 <= y1:
        return None

    sub_frame = frame[y1:y2, x1:x2].copy()
    shifted_pts = pts - np.array([[x1, y1]], dtype=np.int32)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(mask, [shifted_pts], 255)
    masked_crop = cv2.bitwise_and(sub_frame, sub_frame, mask=mask)
    return masked_crop


def run_video_inference(
    video_path: Path,
    model_path: Path,
    scaler_path: Path,
    output_path: Path,
    slots_json: Path | None = None,
    show_window: bool = False,
    frame_stride: int = 1,
) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video tidak ditemukan: {video_path}")
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("Model atau scaler belum ada. Jalankan src/train_knn.py terlebih dahulu.")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    slots = load_or_generate_slots(slots_json, width, height)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps / max(1, frame_stride), (width, height))

    frame_idx = 0
    saved_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % max(1, frame_stride) != 0:
            frame_idx += 1
            continue

        crop_list: list[np.ndarray] = []
        valid_slot_indices: list[int] = []

        for s_idx, slot in enumerate(slots):
            crop = crop_polygon(frame, slot["points"])
            if crop is not None and crop.size > 0:
                crop_list.append(crop)
                valid_slot_indices.append(s_idx)

        empty_count = 0
        occupied_count = 0
        preds_by_slot: dict[int, str] = {}

        if crop_list:
            X_raw = np.vstack([extract_crop_features(c) for c in crop_list])
            X_scaled = scaler.transform(X_raw)
            preds = model.predict(X_scaled)

            for s_idx, pred_label in zip(valid_slot_indices, preds):
                label_str = str(pred_label).strip().lower()
                preds_by_slot[s_idx] = label_str
                if label_str == "empty":
                    empty_count += 1
                else:
                    occupied_count += 1

        # Gambar overlay polygon & label tiap slot
        for s_idx, slot in enumerate(slots):
            pts = np.array(slot["points"], dtype=np.int32)
            label_str = preds_by_slot.get(s_idx, "unknown")
            # Hijau untuk empty, merah untuk not empty
            color = (0, 200, 0) if label_str == "empty" else (0, 0, 220)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

            anchor_x, anchor_y = int(pts[0][0]), max(20, int(pts[0][1]) - 6)
            tag = f"{slot.get('id', f'S{s_idx+1}')}: {label_str}"
            cv2.putText(frame, tag, (anchor_x, anchor_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Panel ringkasan di pojok kiri atas
        total_slots = len(slots)
        summary_text = f"Empty: {empty_count}/{total_slots} | Not Empty: {occupied_count}/{total_slots}"
        cv2.rectangle(frame, (12, 10), (470, 46), (25, 25, 25), -1)
        cv2.putText(frame, summary_text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        writer.write(frame)
        saved_frames += 1

        if show_window:
            cv2.imshow("TelUPark-Vision Video Prediction", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()

    print(f"Selesai! Total frame diproses: {saved_frames}")
    print(f"Hasil video tersimpan di: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediksi ketersediaan slot parkir pada video memakai k-NN.")
    parser.add_argument("--video", type=Path, required=True, help="Path file video input (.mp4 / .avi)")
    parser.add_argument("--slots", type=Path, default=None, help="Path file JSON koordinat slot parkir (opsional)")
    parser.add_argument("--model", type=Path, default=Path("data/processed/knn_model.pkl"))
    parser.add_argument("--scaler", type=Path, default=Path("data/processed/scaler.pkl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predicted_video.mp4"))
    parser.add_argument("--stride", type=int, default=1, help="Proses tiap N frame (default: 1)")
    parser.add_argument("--show", action="store_true", help="Tampilkan preview jendela video saat berjalan")
    args = parser.parse_args()

    run_video_inference(
        video_path=args.video,
        model_path=args.model,
        scaler_path=args.scaler,
        output_path=args.output,
        slots_json=args.slots,
        show_window=args.show,
        frame_stride=args.stride,
    )
