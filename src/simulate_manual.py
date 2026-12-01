import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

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


def simulate_knn_manual(
    csv_path: Path,
    query_idx: int = 0,
    k: int = 5,
    use_scaling: bool = True,
) -> None:
    df = pd.read_csv(csv_path).dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)
    if query_idx < 0 or query_idx >= len(df):
        raise IndexError(f"query_idx harus berada pada rentang 0..{len(df) - 1}")

    X_all = df[FEATURE_COLS].values.astype(np.float64)
    y_all = df["label"].values

    # Pisahkan sampel uji agar tidak dihitung sebagai tetangganya sendiri
    mask_train = np.arange(len(df)) != query_idx
    X_train_raw = X_all[mask_train]
    y_train = y_all[mask_train]
    x_query_raw = X_all[query_idx]
    y_query_true = y_all[query_idx]

    if use_scaling:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        x_query = scaler.transform(x_query_raw.reshape(1, -1))[0]
        space_label = "Standardized (z-score)"
    else:
        X_train = X_train_raw
        x_query = x_query_raw
        space_label = "Raw Features"

    # Hitung jarak Euclidean manual per sampel latih: sqrt(sum((x_i - q_i)^2))
    diff = X_train - x_query
    sq_diff = diff ** 2
    sum_sq = np.sum(sq_diff, axis=1)
    distances = np.sqrt(sum_sq)

    nearest_idx = np.argsort(distances)[:k]
    nearest_dists = distances[nearest_idx]
    nearest_labels = y_train[nearest_idx]

    # Voting mayoritas manual
    unique_labels, counts = np.unique(nearest_labels, return_counts=True)
    manual_pred = unique_labels[int(np.argmax(counts))]

    # Verifikasi silang dengan KNeighborsClassifier scikit-learn
    clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    clf.fit(X_train, y_train)
    sklearn_pred = clf.predict(x_query.reshape(1, -1))[0]

    print("=== Simulasi Perhitungan Manual k-NN ===")
    print(f"Ruang fitur     : {space_label}")
    print(f"Indeks sampel   : {query_idx} (file: {df.loc[query_idx, 'filename'] if 'filename' in df.columns else '-'})")
    print(f"Label aktual    : {y_query_true}")
    print(f"Nilai K         : {k}\n")

    print(f"Top-{k} Tetangga Terdekat (Jarak Euclidean):")
    for rank, (idx_tr, dist_val, lbl_val) in enumerate(zip(nearest_idx, nearest_dists, nearest_labels), start=1):
        fname = df.loc[mask_train].iloc[idx_tr]["filename"] if "filename" in df.columns else f"row_{idx_tr}"
        print(f"  {rank}. {fname:<28} | label: {lbl_val:<9} | jarak: {dist_val:.6f}")

    # Rincian langkah matematika untuk tetangga peringkat ke-1 (siap disalin ke laporan)
    top1_idx = nearest_idx[0]
    print("\nRincian Hitungan Manual ke Tetangga #1:")
    for col, q_val, t_val, d_val, s_val in zip(
        FEATURE_COLS, x_query, X_train[top1_idx], diff[top1_idx], sq_diff[top1_idx]
    ):
        print(f"  {col:<10}: ({q_val:+.4f} - {t_val:+.4f})^2 = ({d_val:+.4f})^2 = {s_val:.6f}")
    print(f"  Jumlah kuadrat selisih = {sum_sq[top1_idx]:.6f}")
    print(f"  Jarak Euclidean (akar) = sqrt({sum_sq[top1_idx]:.6f}) = {distances[top1_idx]:.6f}\n")

    print("Distribusi Voting K Tetangga:")
    for lbl, cnt in zip(unique_labels, counts):
        print(f"  - {lbl}: {cnt}/{k}")

    print(f"\nPrediksi Manual  : {manual_pred}")
    print(f"Prediksi sklearn : {sklearn_pred}")
    print(f"Cocok?           : {'Ya' if manual_pred == sklearn_pred else 'Tidak (cek tie-breaking)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulasi perhitungan jarak & voting k-NN secara manual.")
    parser.add_argument("--csv", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--index", type=int, default=0, help="Indeks baris sampel uji")
    parser.add_argument("--k", type=int, default=5, help="Jumlah tetangga terdekat (K)")
    parser.add_argument("--no-scale", action="store_true", help="Gunakan fitur mentah tanpa StandardScaler")
    args = parser.parse_args()

    simulate_knn_manual(
        csv_path=args.csv,
        query_idx=args.index,
        k=args.k,
        use_scaling=not args.no_scale,
    )
