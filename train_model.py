
# ============================================================
# KLASIFIKASI STATUS KELULUSAN MAHASISWA
# SUPPORT VECTOR MACHINE (SVM)
# PARTICLE SWARM OPTIMIZATION (PSO)
# ============================================================

# 1. IMPORT LIBRARY
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import json
import argparse

from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 2. KONFIGURASI FILE DAN DIREKTORI
# ============================================================

root = Path(__file__).resolve().parent


def locate(name):
    """Mencari file Excel berdasarkan nama file."""

    path = root / (name + ".xlsx")

    if path.exists():
        return path

    matches = list(root.glob(name + "(*).xlsx"))

    if len(matches) != 1:
        raise ValueError(
            f"Pilih satu file untuk {name}: {matches}"
        )

    return matches[0]


parser = argparse.ArgumentParser()

parser.add_argument("--kampus", type=Path)
parser.add_argument("--kuesioner", type=Path)

parser.add_argument(
    "--output",
    type=Path,
    default=root / "hasil_revisi"
)

args = parser.parse_args()


# 3. MEMBACA DATASET
# ============================================================

file_kampus = args.kampus or locate("data_kampus")

file_kuesioner = (
    args.kuesioner
    or locate("Kuesioner_Final_600_Terbaharu")
)

# Membaca data mahasiswa berdasarkan angkatan
data_kampus = pd.read_excel(
    file_kampus,
    sheet_name=["2018", "2019", "2020", "2021"],
    usecols=["NIM", "Nama"]
)

# Menggabungkan seluruh data angkatan
k = pd.concat(
    [
        data.assign(Angkatan_kampus=angkatan)
        for angkatan, data in data_kampus.items()
    ],
    ignore_index=True
)

# Membaca data kuesioner
q = pd.read_excel(file_kuesioner)

# Jumlah data awal
raw = len(k)


# 4. DATA CLEANING
# ============================================================

for data in [k, q]:

    # Menyeragamkan format NIM
    data["NIM"] = (
        data["NIM"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    # Menghapus NIM kosong
    data.dropna(
        subset=["NIM"],
        inplace=True
    )

    # Memeriksa duplikasi NIM
    if data["NIM"].duplicated().any():
        raise ValueError(
            "NIM duplikat: periksa sumber data."
        )


# 5. SELEKSI FITUR DAN PENGGABUNGAN DATA
# ============================================================

# Menentukan 16 fitur penelitian
features = list(q.columns[3:19])

# Menentukan variabel target
target = q.columns[20]

# Validasi struktur dataset
assert len(features) == 16
assert "IPK" in features[0]
assert "lulus" in target

# Menggabungkan data kampus dan kuesioner
# berdasarkan NIM mahasiswa
m = k.merge(
    q,
    on="NIM",
    validate="one_to_one"
)

# Memisahkan fitur dan target
X = m[features].copy()


# 6. TRANSFORMASI DATA
# ============================================================

# Mengubah IPK menjadi data numerik
X[features[0]] = pd.to_numeric(
    X[features[0]],
    errors="raise"
)

# Encoding fitur kategorikal
# Ya = 1 dan Tidak = 0
for column in features[1:]:

    X[column] = (
        X[column]
        .astype(str)
        .str.strip()
        .map({
            "Ya": 1,
            "Tidak": 0
        })
    )

# Encoding variabel target
y = (
    m[target]
    .astype(str)
    .str.strip()
    .map({
        "Ya": 1,
        "Tidak": 0,
        "Tepat Waktu": 1,
        "Tidak Tepat Waktu": 0
    })
)

# Memeriksa nilai kosong setelah transformasi
assert (
    not X.isna().any().any()
    and not y.isna().any()
), "Periksa kategori atau nilai kosong."

# Konversi menjadi array NumPy
X = X.to_numpy(dtype=float)
y = y.to_numpy(dtype=int)


# 7. AUDIT DATASET
# ============================================================

print("\n========== AUDIT DATASET ==========")

print("Jumlah data kampus awal :", raw)
print("Jumlah data kampus      :", len(k))
print("Jumlah data kuesioner   :", len(q))
print("Jumlah data gabungan    :", len(m))
print("Distribusi kelas        :", np.bincount(y))


# 8. PEMBAGIAN DATA TRAINING DAN TESTING
# ============================================================

# Data training = 80%
# Data testing  = 20%

tr, te = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== PEMBAGIAN DATA ==========")

print("Data training :", len(tr))
print("Data testing  :", len(te))

# Konfigurasi 5-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 9. PEMBENTUKAN MODEL SVM
# ============================================================

def build(kernel, scaled, p):
    """Membentuk model SVM berdasarkan parameter PSO."""

    # Konversi posisi partikel menjadi parameter C
    C = 10 ** float(p[0])

    # Parameter tambahan untuk kernel RBF
    parameters = {}

    if kernel == "rbf":
        parameters["gamma"] = 10 ** float(p[1])

    # Membentuk model SVM
    svm = SVC(
        C=C,
        kernel=kernel,
        **parameters
    )

    # Standardisasi menggunakan Z-Score
    if scaled:
        return make_pipeline(
            StandardScaler(),
            svm
        )

    return svm


# 10. KONFIGURASI PARTICLE SWARM OPTIMIZATION
# ============================================================

N_PARTICLES = 15
N_ITERATIONS = 20

W = 0.5
C1 = 1.5
C2 = 1.5

RANDOM_SEED = 42

# Kandidat konfigurasi model
configurations = [
    ("linear", False),
    ("linear", True),
    ("rbf", True)
]

# Penyimpanan riwayat PSO
logs = []

# Penyimpanan kandidat model terbaik
candidates = []


# 11. PROSES OPTIMASI PSO
# ============================================================

for kernel, scaled in configurations:

    print("\n========== OPTIMASI PSO ==========")
    print("Kernel         :", kernel)
    print("Standardisasi :", scaled)

    # Menentukan dimensi partikel
    # Linear = parameter C
    # RBF    = parameter C dan gamma
    dim = 1 if kernel == "linear" else 2

    # Batas bawah dan batas atas posisi partikel
    lo = np.array([-3, -4][:dim])
    hi = np.array([2, 1][:dim])

    # Inisialisasi generator bilangan acak
    rng = np.random.default_rng(RANDOM_SEED)


    # 11.1. Fungsi Fitness
    # --------------------------------------------------------

    def fitness(p):

        model = build(kernel, scaled, p)

        scores = cross_val_score(
            model,
            X[tr],
            y[tr],
            cv=cv,
            scoring="accuracy"
        )

        return scores.mean()


    # 11.2. Inisialisasi Posisi dan Velocity
    # --------------------------------------------------------

    # Posisi awal partikel secara acak
    pos = rng.uniform(
        lo,
        hi,
        (N_PARTICLES, dim)
    )

    # Kecepatan awal seluruh partikel = 0
    vel = np.zeros_like(pos)

    # Personal best awal
    pb = pos.copy()

    # Fitness awal setiap partikel
    pf = np.array([
        fitness(p) for p in pos
    ])

    # Global best awal
    gb = pb[pf.argmax()].copy()

    # Fitness global best awal
    gf = float(pf.max())


    # 11.3. Iterasi Particle Swarm Optimization
    # --------------------------------------------------------

    # Iterasi 0 merupakan kondisi inisialisasi
    # Iterasi 1-20 merupakan proses optimasi

    for i in range(N_ITERATIONS + 1):

        for j in range(N_PARTICLES):

            # Menyimpan kondisi awal partikel
            old = pos[j].copy()
            v = vel[j].copy()

            pp = pb[j].copy()
            gg = gb.copy()

            # Bilangan acak r1 dan r2
            r1, r2 = rng.random((2, dim))

            if i > 0:

                # --------------------------------------------
                # Menghitung Velocity Baru
                # --------------------------------------------

                vel[j] = (
                    W * v
                    + C1 * r1 * (pp - old)
                    + C2 * r2 * (gg - old)
                )

                # --------------------------------------------
                # Menghitung Posisi Baru
                # --------------------------------------------

                pos[j] = np.clip(
                    old + vel[j],
                    lo,
                    hi
                )

                # --------------------------------------------
                # Menghitung Fitness Baru
                # --------------------------------------------

                f = fitness(pos[j])

                # --------------------------------------------
                # Memperbarui Personal Best
                # --------------------------------------------

                if f > pf[j]:

                    pb[j] = pos[j].copy()
                    pf[j] = f

                # --------------------------------------------
                # Memperbarui Global Best
                # --------------------------------------------

                if f > gf:

                    gb = pos[j].copy()
                    gf = float(f)

            else:

                # Fitness pada kondisi inisialisasi
                f = pf[j]


            # 11.4. Menyimpan Riwayat Perhitungan PSO
            # ------------------------------------------------

            logs.append({
                "kernel": kernel,
                "scaled": scaled,
                "iterasi": i,
                "partikel": j + 1,

                "pos_awal": old.tolist(),
                "velocity_awal": v.tolist(),

                "pbest_awal": pp.tolist(),
                "gbest_awal": gg.tolist(),

                "r1": r1.tolist(),
                "r2": r2.tolist(),

                "pos": pos[j].tolist(),
                "velocity": vel[j].tolist(),

                "C": 10 ** pos[j, 0],

                "gamma": (
                    10 ** pos[j, 1]
                    if dim == 2
                    else None
                ),

                "fitness": f,

                "pbest": pb[j].tolist(),
                "gbest": gb.tolist(),

                "gbest_fitness": gf
            })


    # Menyimpan kandidat terbaik setiap konfigurasi
    candidates.append(
        (gf, kernel, scaled, gb.copy())
    )

    print("Fitness terbaik :", gf)
    print("Parameter       :", 10 ** gb, flush=True)


# 12. PEMILIHAN PARAMETER TERBAIK
# ============================================================

# Memilih model dengan fitness tertinggi
gf, kernel, scaled, gb = max(
    candidates,
    key=lambda candidate: candidate[0]
)

best_C = float(10 ** gb[0])

best_gamma = (
    float(10 ** gb[1])
    if kernel == "rbf"
    else None
)

print("\n========== PARAMETER TERBAIK ==========")

print("Kernel         :", kernel)
print("Standardisasi :", scaled)
print("C              :", best_C)
print("Gamma          :", best_gamma)
print("Fitness CV     :", gf)


# 13. TRAINING MODEL SVM DAN SVM-PSO
# ============================================================

# Model SVM dengan parameter hasil optimasi PSO
model = build(
    kernel,
    scaled,
    gb
).fit(
    X[tr],
    y[tr]
)

# Model SVM tanpa optimasi sebagai pembanding
baseline = SVC(
    C=1,
    kernel="linear"
).fit(
    X[tr],
    y[tr]
)


# 14. EVALUASI MODEL
# ============================================================

rows = []

models = [
    ("SVM", baseline),
    ("SVM-PSO", model)
]

for name, estimator in models:

    # Prediksi data testing
    pred = estimator.predict(X[te])

    # Menghitung confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y[te],
        pred,
        labels=[0, 1]
    ).ravel()

    # Menyimpan hasil evaluasi
    rows.append({

        "Model": name,

        "Accuracy": accuracy_score(
            y[te], pred
        ),

        "Precision": precision_score(
            y[te],
            pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y[te],
            pred,
            zero_division=0
        ),

        "F1": f1_score(
            y[te],
            pred,
            zero_division=0
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })


# Menampilkan hasil evaluasi
hasil_evaluasi = pd.DataFrame(rows)

print("\n========== HASIL EVALUASI ==========")

print(
    hasil_evaluasi.to_string(index=False)
)


# 15. MENYIMPAN HASIL PENELITIAN
# ============================================================

out = args.output

out.mkdir(
    parents=True,
    exist_ok=True
)

# Menyimpan riwayat perhitungan PSO
pd.DataFrame(logs).to_csv(
    out / "pso.csv",
    index=False
)

# Menyimpan hasil evaluasi model
hasil_evaluasi.to_csv(
    out / "evaluasi.csv",
    index=False
)

# Menyimpan hasil validasi kandidat model
hasil_validasi = pd.DataFrame([
    {
        "fitness_cv": f,
        "kernel": k,
        "scaled": s,
        "C": 10 ** p[0],

        "gamma": (
            10 ** p[1]
            if k == "rbf"
            else None
        )
    }

    for f, k, s, p in candidates
])

hasil_validasi.to_csv(
    out / "validasi.csv",
    index=False
)

# Menyimpan model SVM-PSO
joblib.dump(
    model,
    out / "model_svm_skripsi.pkl"
)


# 16. MENYIMPAN RINGKASAN PERFORMA MODEL
# ============================================================

pred = model.predict(X[te])

summary = {

    "total_mahasiswa": len(y),

    "akurasi": round(
        rows[-1]["Accuracy"] * 100,
        2
    ),

    "terlambat": int(
        (model.predict(X) == 0).sum()
    ),

    "confusion_matrix": confusion_matrix(
        y[te],
        pred,
        labels=[0, 1]
    ).tolist(),

    "C": best_C,
    "gamma": best_gamma,

    "kernel": kernel,
    "scaled": scaled,

    "fitness_cv": gf,

    "evaluasi": rows,
    "fitur": features
}

# Menyimpan ringkasan dalam format JSON
(out / "performa_model.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== RINGKASAN MODEL ==========")

print(
    json.dumps(summary, indent=2)
)


# 17. EKSPOR DATASET AKTIF
# ============================================================

# Mengekspor seluruh data yang digunakan dalam penelitian
# untuk kebutuhan sinkronisasi database

dataset_aktif = pd.DataFrame({

    "nim": m["NIM"],

    "nama": (
        m["Nama_x"]
        if "Nama_x" in m.columns
        else m["Nama"]
    ),

    "ipk": X[:, 0],

    "status_kelulusan": np.where(
        y == 1,
        "Ya",
        "Tidak"
    )
})

dataset_aktif.to_csv(
    out / "dataset_aktif.csv",
    index=False
)


# 18. INFORMASI PENYELESAIAN
# ============================================================

print("\n====================================")
print("PROSES PENELITIAN SELESAI")
print("====================================")
print("Hasil disimpan pada:", out.resolve())
