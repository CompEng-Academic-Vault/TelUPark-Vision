from pathlib import Path
import numpy as np
import pandas as pd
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
    csv_path = Path("data/processed/features.csv")
    df = pd.read_csv(csv_path).dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)

    # A. Cek baris duplikat persis pada 12 fitur numerik
    exact_dup = df.duplicated(subset=FEATURE_COLS).sum()
    print(f"[1] Duplikat fitur persis di seluruh dataset : {exact_dup}")

    # B. Split train/test (80:20) dan cek apakah ada baris yang nyaris identik antar train & test
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    X_train = train_df[FEATURE_COLS].values.astype(np.float64)
    X_test = test_df[FEATURE_COLS].values.astype(np.float64)

    # Standarisasi berdasarkan statistik X_train saja (tanpa menyentuh X_test)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Cek jarak Euclidean terdekat tiap sampel X_test ke seluruh sampel X_train
    # Semakin mendekati 0.0, semakin mirip sampel test tersebut dengan sampel train
    min_dists = []
    for row in X_test_scaled:
        dists = np.linalg.norm(X_train_scaled - row, axis=1)
        min_dists.append(float(dists.min()))
    min_dists = np.array(min_dists)

    print(f"[2] Jarak minimum X_test ke X_train:")
    print(f"    - Paling kecil (min)   : {min_dists.min():.6f}")
    print(f"    - Median               : {np.median(min_dists):.6f}")
    print(f"    - Jumlah test dgn jarak < 0.05 (nyaris identik): {(min_dists < 0.05).sum()} / {len(X_test)}")

    # C. Uji 5-Fold CV memakai Pipeline (scaler di-fit di tiap fold train saja)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
    ])
    cv_scores = cross_val_score(pipe, X_train, train_df["label"].values, cv=cv, scoring="accuracy")
    print(f"[3] 5-Fold CV Accuracy (K=5, di X_train saja): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print("    Skor per fold:", np.round(cv_scores, 4))


if __name__ == "__main__":
    main()