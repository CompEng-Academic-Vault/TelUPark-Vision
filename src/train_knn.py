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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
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

    # 1. Split awal: X_test disimpan sebagai ujian akhir (tidak dipakai saat memilih K)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 2. 5-Fold Stratified CV di dalam X_train (scaler di-fit per fold di dalam Pipeline)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_candidates = [1, 3, 5, 7, 9, 11, 15]
    cv_mean_scores: list[float] = []
    cv_std_scores: list[float] = []

    for k in k_candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_mean_scores.append(float(scores.mean()))
        cv_std_scores.append(float(scores.std()))

    best_idx = int(np.argmax(cv_mean_scores))
    best_k = k_candidates[best_idx]

    # 3. Fit model final di seluruh X_train lalu evaluasi sekali pada X_test
    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train)
    X_test_scaled = final_scaler.transform(X_test)

    best_model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
    best_model.fit(X_train_scaled, y_train)
    y_pred = best_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label="not empty")
    rec = recall_score(y_test, y_pred, pos_label="not empty")
    f1 = f1_score(y_test, y_pred, pos_label="not empty")

    print("=== Hasil 5-Fold CV (pada X_train) ===")
    for k, m, s in zip(k_candidates, cv_mean_scores, cv_std_scores):
        print(f"  K={k:<2d} -> CV Accuracy: {m:.4f} (+/- {s:.4f})")

    print("\n=== Hasil Evaluasi Akhir (pada X_test) ===")
    print(f"Jumlah data latih : {len(X_train)}")
    print(f"Jumlah data uji   : {len(X_test)}")
    print(f"K terbaik (5-CV)  : {best_k}")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print(f"F1-score          : {f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_dir / "knn_model.pkl")
    joblib.dump(final_scaler, out_dir / "scaler.pkl")

    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.errorbar(k_candidates, cv_mean_scores, yerr=cv_std_scores, marker="o", capsize=4)
    plt.xticks(k_candidates)
    plt.xlabel("Nilai K")
    plt.ylabel("Mean CV Accuracy (5-Fold)")
    plt.title("5-Fold Cross-Validation Accuracy terhadap Variasi Nilai K")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "knn_k_tuning.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, y_pred, labels=["empty", "not empty"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["empty", "not empty"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix k-NN Test Set (K={best_k})")
    plt.tight_layout()
    plt.savefig(fig_dir / "knn_confusion_matrix.png", dpi=150)
    plt.close()

    print(f"Model tersimpan di: {out_dir / 'knn_model.pkl'}")
    print(f"Scaler tersimpan di: {out_dir / 'scaler.pkl'}")
    print(f"Grafik tersimpan di: {fig_dir}")


if __name__ == "__main__":
    main()