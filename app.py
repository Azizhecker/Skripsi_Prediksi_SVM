from flask import Flask, render_template, request, redirect, url_for, session, flash
import pymysql
import pandas as pd
import joblib
import os
import json
import subprocess
from pathlib import Path
import sys
import shutil
import tempfile
from threading import Lock
from flask import abort

app = Flask(__name__)
app.secret_key = 'skripsi_rahasia_banget'

# Konfigurasi Database MySQL (XAMPP)
DB_HOST = 'localhost'
DB_USER = 'root'
DB_PASSWORD = ''
DB_NAME = 'db_skripsi_svm'

def get_db_connection():
    return pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, cursorclass=pymysql.cursors.DictCursor)

# Model dan metrik hasil training
BASE_DIR = Path(__file__).resolve().parent
HASIL_DIR = BASE_DIR / "hasil_revisi"
MODEL_PATH = HASIL_DIR / "model_svm_skripsi.pkl"
PERFORMA_PATH = HASIL_DIR / "performa_model.json"
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024
training_lock = Lock()
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    app.logger.error("Gagal memuat model: %s", e)
    model = None

def muat_performa_ai():
    with training_lock:
        try:
            with open(PERFORMA_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            abort(503, description="Hasil training belum tersedia atau tidak valid.")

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
    ipk = None

    if request.method == 'POST':

        if model is None:
            return "Model AI tidak ditemukan."

        # ===========================
        # INPUT 16 VARIABEL
        # ===========================

        try:
            ipk = float(request.form['ipk'])
        except (ValueError, KeyError):
            return 'IPK tidak valid.', 400
        if not 0 <= ipk <= 4:
            return 'IPK harus berada antara 0 dan 4.', 400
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

        with training_lock:
            prediksi = model.predict(input_data)

        if prediksi[0] == 1:
            hasil_prediksi = "Tepat Waktu"
        else:
            hasil_prediksi = "Tidak Tepat Waktu"

    return render_template(
        "prediksi_user.html",
        hasil=hasil_prediksi,
        ipk=ipk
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
    global model
    if request.method == 'POST':
        kampus = request.files.get('file_kampus')
        kuesioner = request.files.get('file_kuesioner')
        if not all(f and f.filename.lower().endswith('.xlsx') for f in (kampus, kuesioner)):
            flash('Pilih dua file Excel .xlsx.', 'danger')
            return redirect(url_for('admin_kelola_data'))
        if not training_lock.acquire(blocking=False):
            flash('Training sedang berjalan.', 'danger')
            return redirect(url_for('admin_kelola_data'))
        conn = None
        try:
            with tempfile.TemporaryDirectory(dir=BASE_DIR) as tmp:
                tmp = Path(tmp)
                kp, qs = tmp/'data_kampus.xlsx', tmp/'Kuesioner_Final_600_Terbaharu.xlsx'
                kampus.save(kp)
                kuesioner.save(qs)
                output = tmp/'output'
                print("\n===== TRAINING ADMIN DIMULAI =====", flush=True)

                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(BASE_DIR / "train_model.py"),
                        "--kampus", str(kp),
                        "--kuesioner", str(qs),
                        "--output", str(output)
                    ],
                    cwd=BASE_DIR,
                    check=True,
                    timeout=1800
                )

                print("\n===== TRAINING ADMIN SELESAI =====", flush=True)
                new_model = joblib.load(output/'model_svm_skripsi.pkl')
                metrics = json.loads((output/'performa_model.json').read_text())
                data = pd.read_csv(output/'dataset_aktif.csv', dtype={'nim': str})
                if len(data) != metrics['total_mahasiswa']:
                    raise ValueError('Jumlah dataset dan metrik tidak cocok.')
                batch = 'Batch_' + os.urandom(8).hex()
                conn = get_db_connection()
                with conn.cursor() as cursor:
                    cursor.execute('UPDATE data_mahasiswa SET is_active = 0')
                    cursor.executemany("""INSERT INTO data_mahasiswa
                        (nim,nama,ipk,status_kelulusan,is_active,batch_upload)
                        VALUES (%s,%s,%s,%s,1,%s)""", [
                        (r.nim, str(r.nama), float(r.ipk), r.status_kelulusan, batch)
                        for r in data.itertuples(index=False)])
                # Simpan input dan output bersama; cadangkan hasil lama sebelum aktivasi.
                shutil.copy2(kp, output/'data_kampus.xlsx')
                shutil.copy2(qs, output/'Kuesioner_Final_600_Terbaharu.xlsx')
                backup = tmp/'backup'
                had_old = HASIL_DIR.exists()
                if had_old:
                    HASIL_DIR.rename(backup)
                try:
                    output.rename(HASIL_DIR)
                    conn.commit()
                except Exception:
                    if HASIL_DIR.exists():
                        shutil.rmtree(HASIL_DIR)
                    if had_old:
                        backup.rename(HASIL_DIR)
                    raise
                model = new_model
                flash(f"Training berhasil: {len(data)} mahasiswa, akurasi {metrics['akurasi']:.2f}%.", 'success')
        except Exception:
            if conn is not None:
                conn.rollback()
            app.logger.exception('Upload atau training gagal')
            flash('Upload/training gagal. Periksa terminal dan format dataset.', 'danger')
        finally:
            if conn is not None:
                conn.close()
            training_lock.release()
        return redirect(url_for('admin_kelola_data'))
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute('SELECT * FROM data_mahasiswa ORDER BY id DESC')
            data_semua = cursor.fetchall()
    finally:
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
    app.run(
        debug=True,
        use_reloader=False,
        threaded=True
    )