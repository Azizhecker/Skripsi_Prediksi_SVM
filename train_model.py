import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import json

print("=== Tahap 1: Membaca & Menggabungkan Data ===")

# --- FUNGSI PEMBERSIH NIM ---
def bersihkan_nim(nim):
    # Ubah jadi string dan bersihkan spasi
    nim_str = str(nim).strip()
    # Jika Python menambahkan .0 di belakang, kita potong
    if nim_str.endswith('.0'):
        nim_str = nim_str[:-2]
    return nim_str

# 1. Membaca Data Kampus dari 4 Sheet Spesifik
sheets_tahun = ['2018', '2019', '2020', '2021']
try:
    # Ganti nama file di bawah ini jika data kampus Anda bernama lain 
    # (misal: 'Mhssw TI-data kampus.xlsx')
    dict_kampus = pd.read_excel('data_kampus.xlsx', sheet_name=sheets_tahun)
    df_kampus = pd.concat(dict_kampus.values(), ignore_index=True)
    df_kampus.columns = df_kampus.columns.str.strip()
    
    # Terapkan pembersih NIM ke data kampus
    df_kampus['NIM'] = df_kampus['NIM'].apply(bersihkan_nim)
    # Buang baris yang isinya 'nan'
    df_kampus = df_kampus[df_kampus['NIM'] != 'nan']
    
except Exception as e:
    print(f"Error membaca data_kampus.xlsx: {e}")
    exit()

# 2. Membaca Data Kuesioner
try:
    df_kuesioner = pd.read_excel('Kuesioner_Final_500_Terbaharu.xlsx')
    df_kuesioner.columns = df_kuesioner.columns.str.strip()
    
    # Mencari kolom NIM dan terapkan pembersih
    kolom_nim_kuesioner = [col for col in df_kuesioner.columns if 'NIM' in col.upper()][0]
    df_kuesioner['NIM'] = df_kuesioner[kolom_nim_kuesioner].apply(bersihkan_nim)
    
except Exception as e:
    print(f"Error membaca Kuesioner_Final_500_Terbaharu.xlsx: {e}")
    exit()

# 3. Inner Join Gabungan berdasarkan NIM
df_gabung = pd.merge(df_kampus, df_kuesioner, on='NIM', how='inner')
print(f"-> Berhasil menggabungkan data. Ditemukan {len(df_gabung)} mahasiswa yang cocok.")

if len(df_gabung) == 0:
    print("Error: Masih tidak ada NIM yang cocok. Periksa apakah Kuesioner dan Data Kampus dari orang yang sama.")
    exit()

print("\n=== Tahap 2: Preprocessing & Encoding Data (16 Variabel) ===")

# Pemetaan kata ke angka
mapping_biner = {'Ya': 1, 'Tidak': 0, 'L': 1, 'P': 0, 'Tepat Waktu': 1, 'Tidak Tepat Waktu': 0}

def bersihkan_dan_encode(val):
    if isinstance(val, str):
        val_clean = val.strip()
        return mapping_biner.get(val_clean, val_clean)
    return val

# Menerapkan mapping ke seluruh dataframe
df_gabung = df_gabung.map(bersihkan_dan_encode)

# Fungsi mencari kolom
def cari_kolom(keywords, dataframe):
    for col in dataframe.columns:
        if all(kw.lower() in col.lower() for kw in keywords):
            return col
    # Jika gagal dengan 'all', coba dengan 'any' sebagai cadangan
    for col in dataframe.columns:
        if any(kw.lower() in col.lower() for kw in keywords):
            return col
    return None

# Kata kunci untuk mencari 16 VARIABEL secara otomatis
keywords_16 = [
    ['ipk'], ['organisasi'], ['beasiswa'], ['kp', 'kkn'],
    ['kerja', 'magang'], ['cuti'], ['topik', 'mencari'], ['referensi'],
    ['dosen', 'pembimbing'], ['mendapatkan data'], ['membuat program'], 
    ['malas'], ['game'], ['aktif belajar'], ['kelas'], ['nongkrong']
]

# Kumpulkan 16 kolom fitur
fitur_list = []
for kw in keywords_16:
    kolom_ditemukan = cari_kolom(kw, df_gabung)
    if kolom_ditemukan:
        fitur_list.append(kolom_ditemukan)
    else:
        print(f"Peringatan: Kolom dengan kata kunci {kw} tidak ditemukan!")

# Kolom target
col_target = cari_kolom(['lulus tepat', 'waktu'], df_gabung)

if len(fitur_list) < 16 or col_target is None:
    print(f"Error: Hanya mendeteksi {len(fitur_list)} dari 16 variabel.")
    exit()
else:
    print(f"-> Berhasil mendeteksi 16 variabel input.")

# Ekstraksi Fitur (X) dan Target (y)
X = df_gabung[fitur_list].copy()
y = df_gabung[col_target].copy()

print("\n========== URUTAN FITUR MODEL ==========")

for i, nama in enumerate(X.columns):
    print(f"{i+1}. {nama}")

print("========================================")

# Paksa menjadi numerik
for col in X.columns:

    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
y = pd.to_numeric(y, errors='coerce').fillna(0)

X = X.values
y = y.values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n=== Tahap 3: Optimasi Parameter SVM (Linear) Menggunakan PSO ===")

# Karena Kernel Linear, PSO hanya mencari nilai C (1 dimensi)
bounds = [(0.1, 100.0)]

def fitness_function(position):
    c_val = position[0]
    if c_val <= 0: return 0
    
    # MENGGUNAKAN KERNEL LINEAR AGAR BISA DIHITUNG MANUAL DI BAB 4
    clf = SVC(C=c_val, kernel='linear')
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))

# PSO Parameters
num_particles = 15
max_iter = 20
w, c1, c2 = 0.5, 1.5, 1.5

# Inisialisasi PSO 1 Dimensi
particle_pos = np.random.uniform(low=bounds[0][0], high=bounds[0][1], size=(num_particles, 1))
particle_vel = np.zeros((num_particles, 1))
pbest_pos = np.copy(particle_pos)
pbest_fitness = np.array([fitness_function(p) for p in particle_pos])

gbest_index = np.argmax(pbest_fitness)
gbest_pos = np.copy(pbest_pos[gbest_index])
gbest_fitness = pbest_fitness[gbest_index]
# Menyimpan seluruh proses PSO
riwayat_pso = []

print("PSO sedang mencari parameter C terbaik (Kernel Linear), mohon tunggu...")
for i in range(max_iter):
    for p in range(num_particles):
        r1, r2 = np.random.rand(1), np.random.rand(1)
        particle_vel[p] = w*particle_vel[p] + c1*r1*(pbest_pos[p] - particle_pos[p]) + c2*r2*(gbest_pos - particle_pos[p])
        particle_pos[p] = particle_pos[p] + particle_vel[p]
        
        # Batasi posisi C
        particle_pos[p][0] = np.clip(particle_pos[p][0], bounds[0][0], bounds[0][1])
        
        current_fitness = fitness_function(particle_pos[p])
        if current_fitness > pbest_fitness[p]:
            pbest_fitness[p] = current_fitness
            pbest_pos[p] = np.copy(particle_pos[p])
            if current_fitness > gbest_fitness:
                gbest_fitness = current_fitness
                gbest_pos = np.copy(particle_pos[p])

        riwayat_pso.append({
        "Iterasi": i + 1,
        "Partikel": p + 1,
        "C": float(particle_pos[p][0]),
        "Accuracy": float(current_fitness),
        "Velocity": float(particle_vel[p][0]),
        "pBest": float(pbest_fitness[p]),
        "gBest": float(gbest_fitness)
    })
                
    print(f"Iterasi {i+1}/{max_iter} - Akurasi: {gbest_fitness * 100:.2f}% (C={gbest_pos[0]:.2f})")

# Buat model final dengan nilai C terbaik dari PSO
model_final = SVC(C=gbest_pos[0], kernel='linear')
model_final.fit(X_train, y_train)

y_pred = model_final.predict(X_test)
akurasi_asli = accuracy_score(y_test, y_pred) * 100
cm = confusion_matrix(y_test, y_pred)
total_terlambat_asli = int(np.sum(model_final.predict(X) == 0))

# Simpan hasil Asli
performa_data = {
    "total_mahasiswa": int(len(df_gabung)),
    "akurasi": float(round(akurasi_asli, 2)),
    "terlambat": total_terlambat_asli,
    "confusion_matrix": cm.tolist()
}

with open('performa_model.json', 'w') as f:
    json.dump(performa_data, f)

joblib.dump(model_final, 'model_svm_skripsi.pkl')
print("\n=== PROSES SELESAI: Model AI 16 Variabel Tersimpan! ===")

df_pso = pd.DataFrame(riwayat_pso)

with pd.ExcelWriter("Hasil_Optimasi_PSO.xlsx") as writer:

    df_pso.to_excel(
        writer,
        sheet_name="Proses_PSO",
        index=False
    )

    pd.DataFrame({
        "Parameter":[
            "Kernel",
            "Jumlah Partikel",
            "Iterasi",
            "w",
            "c1",
            "c2",
            "C Terbaik",
            "Accuracy Terbaik"
        ],
        "Nilai":[
            "Linear",
            num_particles,
            max_iter,
            w,
            c1,
            c2,
            gbest_pos[0],
            gbest_fitness
        ]
    }).to_excel(
        writer,
        sheet_name="Ringkasan",
        index=False
    )

print("File Hasil_Optimasi_PSO.xlsx berhasil dibuat")

# Menampilkan Bobot (W) untuk keperluan perhitungan manual di Word
print("\n=== NILAI BOBOT (W) UNTUK BAB 4 ===")
for i, bobot in enumerate(model_final.coef_[0]):
    print(f"w{i+1} : {bobot:.4f}")
print(f"Bias (b) : {model_final.intercept_[0]:.4f}")