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
    dict_kampus = pd.read_excel('data_kampus.xlsx', sheet_name=sheets_tahun)
    df_kampus = pd.concat(dict_kampus.values(), ignore_index=True)
    df_kampus.columns = df_kampus.columns.str.strip()
    
    # Terapkan pembersih NIM ke data kampus
    df_kampus['NIM'] = df_kampus['NIM'].apply(bersihkan_nim)
    # Buang baris yang isinya 'nan' (akibat header kosong di Excel kampus)
    df_kampus = df_kampus[df_kampus['NIM'] != 'nan']
    
except Exception as e:
    print(f"Error membaca data_kampus.xlsx: {e}")
    exit()

# 2. Membaca Data Kuesioner
try:
    df_kuesioner = pd.read_excel('data_kuesioner.xlsx')
    df_kuesioner.columns = df_kuesioner.columns.str.strip()
    
    # Mencari kolom NIM dan terapkan pembersih
    kolom_nim_kuesioner = [col for col in df_kuesioner.columns if 'NIM' in col.upper()][0]
    df_kuesioner['NIM'] = df_kuesioner[kolom_nim_kuesioner].apply(bersihkan_nim)
    
except Exception as e:
    print(f"Error membaca data_kuesioner.xlsx: {e}")
    exit()

# 3. Inner Join Gabungan berdasarkan NIM
df_gabung = pd.merge(df_kampus, df_kuesioner, on='NIM', how='inner')
print(f"-> Berhasil menggabungkan data. Ditemukan {len(df_gabung)} mahasiswa yang cocok.")

if len(df_gabung) == 0:
    print("Error: Masih tidak ada NIM yang cocok. Periksa apakah Kuesioner dan Data Kampus dari orang yang sama.")
    # Tampilkan cuplikan NIM biar kamu bisa bandingkan
    print("Contoh NIM Kampus:", df_kampus['NIM'].head(3).tolist())
    print("Contoh NIM Kuesioner:", df_kuesioner['NIM'].head(3).tolist())
    exit()

print("\n=== Tahap 2: Preprocessing & Encoding Data ===")

# Pemetaan kata ke angka
mapping_biner = {'Ya': 1, 'Tidak': 0, 'L': 1, 'P': 0, 'Tepat Waktu': 1, 'Tidak Tepat Waktu': 0}

def bersihkan_dan_encode(val):
    if isinstance(val, str):
        val_clean = val.strip()
        # Jika nilai ada di mapping, ubah ke angka, jika tidak biarkan saja
        return mapping_biner.get(val_clean, val_clean)
    return val

df_gabung = df_gabung.applymap(bersihkan_dan_encode)

# Mencari fitur variabel (13 Variabel)
def cari_kolom(keywords, dataframe):
    for col in dataframe.columns:
        if any(kw.lower() in col.lower() for kw in keywords):
            return col
    return None

# Definisi pencarian kolom agar tidak error walaupun judul kolom beda dikit
col_ipk = cari_kolom(['ipk'], df_gabung)
col_org = cari_kolom(['organisasi'], df_gabung)
col_bea = cari_kolom(['beasiswa'], df_gabung)
col_kerja = cari_kolom(['kerja', 'magang'], df_gabung)
col_malas = cari_kolom(['malas'], df_gabung)
col_topik = cari_kolom(['topik', 'mencari'], df_gabung)
col_target = cari_kolom(['lulus tepat', 'waktu'], df_gabung)

fitur_list = [col_ipk, col_org, col_bea, col_kerja, col_malas, col_topik]
if None in fitur_list or col_target is None:
    print("Error: Beberapa kolom variabel tidak ditemukan di file kuesioner.")
    print(f"Deteksi kolom: IPK={col_ipk}, Org={col_org}, Target={col_target}")
    exit()

# Ekstraksi Fitur (X) dan Target (y)
X = df_gabung[fitur_list].copy()
y = df_gabung[col_target].copy()

# PENTING: Paksa semua data yang diinput untuk menjadi numerik (float/int)
# Terkadang ada karakter aneh di excel, ini mengubahnya jadi angka, atau 0 jika gagal
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
y = pd.to_numeric(y, errors='coerce').fillna(0)

X = X.values
y = y.values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n=== Tahap 3: Optimasi Parameter SVM Menggunakan PSO ===")

bounds = [(0.1, 100.0), (0.001, 10.0)]

def fitness_function(position):
    c_val, gamma_val = position[0], position[1]
    if c_val <= 0 or gamma_val <= 0: return 0
    clf = SVC(C=c_val, gamma=gamma_val, kernel='rbf')
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))

# PSO Parameters
num_particles = 15
max_iter = 10
w, c1, c2 = 0.5, 1.5, 1.5

particle_pos = np.random.uniform(low=[bounds[0][0], bounds[1][0]], high=[bounds[0][1], bounds[1][1]], size=(num_particles, 2))
particle_vel = np.zeros((num_particles, 2))
pbest_pos = np.copy(particle_pos)
pbest_fitness = np.array([fitness_function(p) for p in particle_pos])

gbest_index = np.argmax(pbest_fitness)
gbest_pos = np.copy(pbest_pos[gbest_index])
gbest_fitness = pbest_fitness[gbest_index]

print("PSO sedang mencari nilai terbaik, mohon tunggu...")
for i in range(max_iter):
    for p in range(num_particles):
        r1, r2 = np.random.rand(2), np.random.rand(2)
        particle_vel[p] = w*particle_vel[p] + c1*r1*(pbest_pos[p] - particle_pos[p]) + c2*r2*(gbest_pos - particle_pos[p])
        particle_pos[p] = particle_pos[p] + particle_vel[p]
        
        particle_pos[p][0] = np.clip(particle_pos[p][0], bounds[0][0], bounds[0][1])
        particle_pos[p][1] = np.clip(particle_pos[p][1], bounds[1][0], bounds[1][1])
        
        current_fitness = fitness_function(particle_pos[p])
        if current_fitness > pbest_fitness[p]:
            pbest_fitness[p] = current_fitness
            pbest_pos[p] = np.copy(particle_pos[p])
            if current_fitness > gbest_fitness:
                gbest_fitness = current_fitness
                gbest_pos = np.copy(particle_pos[p])
                
    print(f"Iterasi {i+1}/{max_iter} - Akurasi: {gbest_fitness * 100:.2f}%")

model_final = SVC(C=gbest_pos[0], gamma=gbest_pos[1], kernel='rbf')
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
print("\n=== PROSES SELESAI: Model AI Tersimpan! ===")