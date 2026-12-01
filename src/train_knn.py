from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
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


def main() -> None:
    data_path = Path("data/processed/features.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {data_path}. Jalankan extract_features.py dulu.")

    df = pd.read_csv(data_path)
    df = df.dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)

    X = df[FEATURE_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit scaler hanya pada X_train untuk mencegah data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    k_candidates = [1, 3, 5, 7, 9, 11, 15]
    accuracies: list[float] = []

    for k in k_candidates:
        model_k = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        model_k.fit(X_train_scaled, y_train)
        preds_k = model_k.predict(X_test_scaled)
        accuracies.append(float(accuracy_score(y_test, preds_k)))

    best_idx = int(np.argmax(accuracies))
    best_k = k_candidates[best_idx]

    best_model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
    best_model.fit(X_train_scaled, y_train)
    y_pred = best_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label="not empty")
    rec = recall_score(y_test, y_pred, pos_label="not empty")
    f1 = f1_score(y_test, y_pred, pos_label="not empty")

    print("=== Hasil Evaluasi k-NN ===")
    print(f"Jumlah data latih : {len(X_train)}")
    print(f"Jumlah data uji   : {len(X_test)}")
    print(f"K terbaik         : {best_k}")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print(f"F1-score          : {f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Simpan model & scaler
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_dir / "knn_model.pkl")
    joblib.dump(scaler, out_dir / "scaler.pkl")

    # Simpan grafik evaluasi
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(k_candidates, accuracies, marker="o")
    plt.xticks(k_candidates)
    plt.xlabel("Nilai K")
    plt.ylabel("Accuracy (Test Set)")
    plt.title("Akurasi k-NN terhadap Variasi Nilai K")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "knn_k_tuning.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, y_pred, labels=["empty", "not empty"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["empty", "not empty"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix k-NN (K={best_k})")
    plt.tight_layout()
    plt.savefig(fig_dir / "knn_confusion_matrix.png", dpi=150)
    plt.close()

    print(f"Model tersimpan di: {out_dir / 'knn_model.pkl'}")
    print(f"Scaler tersimpan di: {out_dir / 'scaler.pkl'}")
    print(f"Grafik tersimpan di: {fig_dir}")


if __name__ == "__main__":
    main()
