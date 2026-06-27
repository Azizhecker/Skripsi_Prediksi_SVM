from flask import Flask, render_template, request
import joblib
import pandas as pd
import json
import os

app = Flask(__name__)

try:
    model = joblib.load('model_svm_skripsi.pkl')
except:
    model = None

@app.route('/')
def index():
    if os.path.exists('performa_model.json'):
        with open('performa_model.json', 'r') as f:
            data_performa = json.load(f)
        total_data_mhs = data_performa.get("total_mahasiswa", 0)
        akurasi_model = data_performa.get("akurasi", 0.0)
        total_terlambat = data_performa.get("terlambat", 0)
    else:
        total_data_mhs = 0
        akurasi_model = 0.0
        total_terlambat = 0

    # Menghitung mahasiswa tepat waktu untuk data grafik
    tepat_waktu = total_data_mhs - total_terlambat

    return render_template('index.html', 
                           total=total_data_mhs, 
                           akurasi=akurasi_model, 
                           terlambat=total_terlambat,
                           tepat_waktu=tepat_waktu)

@app.route('/data')
def data_mahasiswa():
    try:
        df = pd.read_excel('data_kuesioner.xlsx')
        df = df.fillna('-') 
        kolom_tampil = ['NIM', 'Nama', 'Angkatan', 'IPK terakhir Anda', 'Apakah lulus tepat waktu atau tidak?']
        kolom_yg_ada = [col for col in kolom_tampil if col in df.columns]
        if not kolom_yg_ada:
            kolom_yg_ada = list(df.columns[:5])
        data_list = df[kolom_yg_ada].to_dict(orient='records')
        kolom_keys = kolom_yg_ada
    except Exception as e:
        data_list = []
        kolom_keys = []
    return render_template('data.html', data=data_list, kolom=kolom_keys)

@app.route('/evaluasi')
def evaluasi_model():
    cm_data = [[0, 0], [0, 0]]
    akurasi = 0
    if os.path.exists('performa_model.json'):
        with open('performa_model.json', 'r') as f:
            data = json.load(f)
            cm_data = data.get("confusion_matrix", cm_data)
            akurasi = data.get("akurasi", 0)
    return render_template('evaluasi.html', cm=cm_data, akurasi=akurasi)

@app.route('/prediksi', methods=['GET', 'POST'])
def prediksi():
    hasil_prediksi = None
    if request.method == 'POST':
        if model is None:
            return "Error: File model_svm_skripsi.pkl tidak ditemukan."
        ipk = float(request.form.get('ipk'))
        organisasi = int(request.form.get('organisasi'))
        beasiswa = int(request.form.get('beasiswa'))
        penghasilan = int(request.form.get('penghasilan'))
        rasa_malas = int(request.form.get('rasa_malas'))
        kesulitan_topik = int(request.form.get('kesulitan_topik'))
        
        # Kirim data tanpa nama kolom (bentuk list) agar tidak error
        input_data = [[ipk, organisasi, beasiswa, penghasilan, rasa_malas, kesulitan_topik]]
        prediksi = model.predict(input_data)
        
        hasil_prediksi = "Tepat Waktu" if prediksi[0] == 1 else "Tidak Tepat Waktu"
    return render_template('prediksi.html', hasil=hasil_prediksi)

# --- ROUTE BARU: CARA KERJA & KESIMPULAN ---
@app.route('/cara-kerja')
def cara_kerja():
    return render_template('cara_kerja.html')

@app.route('/kesimpulan')
def kesimpulan():
    akurasi = 0
    if os.path.exists('performa_model.json'):
        with open('performa_model.json', 'r') as f:
            data = json.load(f)
            akurasi = data.get("akurasi", 0)
    return render_template('kesimpulan.html', akurasi=akurasi)

if __name__ == '__main__':
    app.run(debug=True)