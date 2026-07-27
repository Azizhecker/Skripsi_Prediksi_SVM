from flask import Flask, render_template, request, redirect, url_for, session, flash
import pymysql
import pandas as pd
import joblib
import os
import json
import subprocess

app = Flask(__name__)
app.secret_key = 'skripsi_rahasia_banget'

# Konfigurasi Database MySQL (XAMPP)
DB_HOST = 'localhost'
DB_USER = 'root'
DB_PASSWORD = ''
DB_NAME = 'db_skripsi_svm'

def get_db_connection():
    return pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, cursorclass=pymysql.cursors.DictCursor)

# Memuat Model AI & Metrik Hasil Training secara Dinamis
try:
    model = joblib.load('model_svm_skripsi.pkl')
except:
    model = None

def muat_performa_ai():
    try:
        with open('performa_model.json', 'r') as f:
            return json.load(f)
    except:
        # Nilai default skripsi sesuai data latihan terakhirmu jika file json belum terbentuk
        return {
            "total_mahasiswa": 448,
            "akurasi": 63.33,
            "terlambat": 211,
            "confusion_matrix": [
            [38, 12],
            [21, 19]
        ]
        }

# ==========================================
# ROUTE USER (Tampilan Korporat / Biru Terang)
# ==========================================

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/home')
def index_user():
    performa = muat_performa_ai()
    return render_template('index_user.html', performa=performa)

@app.route('/data')
def data_user():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM data_mahasiswa WHERE is_active = 1 ORDER BY id DESC")
    data = cursor.fetchall()
    conn.close()
    return render_template('data_user.html', data=data)

@app.route('/prediksi', methods=['GET', 'POST'])
def prediksi_user():
    hasil_prediksi = None

    if request.method == 'POST':

        if model is None:
            return "Model AI tidak ditemukan."

        # ===========================
        # INPUT 16 VARIABEL
        # ===========================

        ipk = float(request.form['ipk'])
        organisasi = int(request.form['organisasi'])
        beasiswa = int(request.form['beasiswa'])
        kp_kkn = int(request.form['kp_kkn'])
        kerja = int(request.form['kerja'])
        cuti = int(request.form['cuti'])
        kesulitan_topik = int(request.form['kesulitan_topik'])
        referensi = int(request.form['referensi'])
        dosen = int(request.form['dosen'])
        data = int(request.form['data'])
        program = int(request.form['program'])
        rasa_malas = int(request.form['rasa_malas'])
        game = int(request.form['game'])
        aktif_belajar = int(request.form['aktif_belajar'])
        kelas = int(request.form['kelas'])
        nongkrong = int(request.form['nongkrong'])

        # ===========================
        # SUSUN SESUAI URUTAN TRAINING
        # ===========================

        input_data = [[
            ipk,
            organisasi,
            beasiswa,
            kp_kkn,
            kerja,
            cuti,
            kesulitan_topik,
            referensi,
            dosen,
            data,
            program,
            rasa_malas,
            game,
            aktif_belajar,
            kelas,
            nongkrong
        ]]

        prediksi = model.predict(input_data)

        if prediksi[0] == 1:
            hasil_prediksi = "Tepat Waktu"
        else:
            hasil_prediksi = "Tidak Tepat Waktu"

    return render_template(
        "prediksi_user.html",
        hasil=hasil_prediksi
    )

@app.route('/evaluasi')
def evaluasi_user():
    performa = muat_performa_ai()
    return render_template('evaluasi_user.html', performa=performa)

@app.route('/cara-kerja')
def cara_kerja_user():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT teks FROM konten_web WHERE halaman='cara_kerja'")
    row = cursor.fetchone()
    konten = row['teks'] if row else "Konten default cara kerja sistem belum diatur oleh admin."
    conn.close()
    return render_template('cara_kerja_user.html', konten=konten)

@app.route('/kesimpulan')
def kesimpulan_user():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT teks FROM konten_web WHERE halaman='kesimpulan'")
    row = cursor.fetchone()
    konten = row['teks'] if row else "Konten default kesimpulan penelitian belum diatur oleh admin."
    conn.close()
    return render_template('kesimpulan_user.html', konten=konten)

# ==========================================
# ROUTE ADMIN (Tampilan Dashboard Kantor / Kiri)
# ==========================================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == 'admin' and password == 'admin123':
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Username atau Password salah!', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('admin_logged_in', None)
    return redirect(url_for('index_user'))

def login_required(f):
    def wrap(*args, **kwargs):
        if 'admin_logged_in' in session:
            return f(*args, **kwargs)
        else:
            flash('Anda harus login sebagai Admin!', 'danger')
            return redirect(url_for('login'))
    wrap.__name__ = f.__name__
    return wrap

@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    performa = muat_performa_ai()
    return render_template('admin_dashboard.html', performa=performa)

@app.route('/admin/kelola-data', methods=['GET', 'POST'])
@login_required
def admin_kelola_data():
    conn = get_db_connection()
    cursor = conn.cursor()

    if request.method == 'POST' and 'file_excel' in request.files:
        file_kampus = request.files['file_kampus']
        file_kuesioner = request.files['file_kuesioner']
        if file_kampus.filename != '' and file_kuesioner.filename != '':
            cursor.execute("UPDATE data_mahasiswa SET is_active = 0")
            df_kampus = pd.read_excel(file_kampus)
            df_kuesioner = pd.read_excel(file_kuesioner)
            batch_name = "Batch_" + os.urandom(4).hex()
            
            for index, row in df_kampus.iterrows():
                cursor.execute("""
                    INSERT INTO data_mahasiswa (nim, nama, ipk, status_kelulusan, is_active, batch_upload)
                    VALUES (%s, %s, %s, %s, 1, %s)
                """, (str(row.get('NIM', '')).split('.')[0], row.get('Nama', ''), row.get('IPK terakhir Anda', 0), row.get('Apakah lulus tepat waktu atau tidak?', ''), batch_name))
            
                conn.commit()

                subprocess.run(["python","train_model.py"])

                global model
                model = joblib.load("model_svm_skripsi.pkl")

                flash(
                    "Data berhasil diupload dan model berhasil diperbarui!",
                    "success"
                )

    cursor.execute("SELECT * FROM data_mahasiswa ORDER BY id DESC")
    data_semua = cursor.fetchall()
    conn.close()
    return render_template('admin_kelola_data.html', data=data_semua)

@app.route('/admin/edit-konten', methods=['GET', 'POST'])
@login_required
def admin_edit_konten():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if request.method == 'POST':
        cara_kerja = request.form['cara_kerja']
        kesimpulan = request.form['kesimpulan']
        cursor.execute("UPDATE konten_web SET teks=%s WHERE halaman='cara_kerja'", (cara_kerja,))
        cursor.execute("UPDATE konten_web SET teks=%s WHERE halaman='kesimpulan'", (kesimpulan,))
        conn.commit()
        flash('Konten skripsi berhasil diperbarui!', 'success')
        
    cursor.execute("SELECT * FROM konten_web")
    rows = cursor.fetchall()
    konten_dict = {row['halaman']: row['teks'] for row in rows}
    conn.close()
    return render_template('admin_edit_konten.html', konten=konten_dict)

if __name__ == '__main__':
    app.run(debug=True)