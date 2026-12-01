import argparse
import json
from pathlib import Path
import cv2

points_current: list[list[int]] = []
slots_saved: list[dict] = []
base_frame = None
window_name = "Pick Slot Corners (4 clicks per slot)"


def redraw(frame):
    canvas = frame.copy()
    # Gambar slot yang sudah tersimpan
    for s in slots_saved:
        pts = s["points"]
        for i in range(len(pts)):
            p1 = tuple(pts[i])
            p2 = tuple(pts[(i + 1) % len(pts)])
            cv2.line(canvas, p1, p2, (0, 220, 0), 2)
        cv2.putText(canvas, s["id"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Gambar titik yang sedang diklik untuk slot aktif
    for idx, pt in enumerate(points_current):
        cv2.circle(canvas, tuple(pt), 4, (0, 0, 255), -1)
        cv2.putText(canvas, str(idx + 1), (pt[0] + 5, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    cv2.imshow(window_name, canvas)


def on_mouse(event, x, y, flags, param):
    global points_current, slots_saved, base_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        points_current.append([int(x), int(y)])
        if len(points_current) == 4:
            slot_id = f"S{len(slots_saved) + 1}"
            slots_saved.append({"id": slot_id, "points": points_current.copy()})
            print(f"Tersimpan {slot_id}: {points_current}")
            points_current = []
        redraw(base_frame)


def main():
    global points_current, slots_saved, base_frame
    parser = argparse.ArgumentParser(description="Pilih 4 titik sudut tiap slot parkir dari frame pertama video.")
    parser.add_argument("--video", type=Path, required=True, help="Path file video input")
    parser.add_argument("--output", type=Path, default=Path("data/slots.json"), help="Path output JSON")
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {args.video}")

    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Gagal membaca frame pertama video.")

    base_frame = frame
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw(base_frame)

    print("Petunjuk:")
    print("- Klik kiri 4 titik sudut searah jarum jam untuk 1 slot parkir.")
    print("- Tekan 'u' untuk membatalkan 1 slot terakhir yang tersimpan.")
    print("- Tekan 's' atau 'q' untuk menyimpan ke JSON dan keluar.")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and slots_saved:
            removed = slots_saved.pop()
            points_current = []
            print(f"Dibatalkan: {removed['id']}")
            redraw(base_frame)
        elif key in (ord("s"), ord("q")):
            break

    cv2.destroyAllWindows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"slots": slots_saved}, indent=2), encoding="utf-8")
    print(f"Total slot tersimpan: {len(slots_saved)} -> {args.output}")


if __name__ == "__main__":
    main()