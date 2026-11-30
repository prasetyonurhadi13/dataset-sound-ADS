# Heartbeat Sounds Explorer (MFCC + DTW)

Dashboard Streamlit untuk Tugas Week 13: putar suara, lihat waveform/spektrogram/MFCC,
cari klip termirip dengan DTW, peta MDS interaktif, evaluasi, dan uji rekaman sendiri.

## Struktur
```
app.py              # aplikasi Streamlit
prepare_sample.py   # membuat folder data/ ringan dari dataset asli
requirements.txt
.streamlit/config.toml
data/               # file .wav (dibuat oleh prepare_sample.py, ikut di-commit)
```

## 1. Siapkan data (sekali saja, di komputer kalian)
```bash
pip install kagglehub librosa soundfile numpy pandas
python -c "import kagglehub; print(kagglehub.dataset_download('kinguistics/heartbeat-sounds'))"
python prepare_sample.py <path_yang_dicetak_di_atas> 30
```
Hasilnya folder `data/` berisi sekitar 30 klip per kelas (beberapa MB). Folder ini yang di-commit,
jadi aplikasi yang sudah deploy tidak perlu mengunduh dari Kaggle.

## 2. Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy ke Streamlit Community Cloud (gratis)
1. Buat repository GitHub baru, lalu upload isi folder ini (termasuk `data/`).
   ```bash
   git init && git add . && git commit -m "Heartbeat dashboard"
   git branch -M main
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repository, branch `main`, dan main file path `app.py`.
4. Di **Advanced settings** pilih Python 3.11, lalu **Deploy**.
5. Build pertama sekitar beberapa menit (librosa + numba). Hasilnya URL `*.streamlit.app` yang bisa dikumpulkan.

## Catatan
- Jalankan pertama kali agak lambat karena matriks DTW dihitung dan di-cache (makin banyak klip, makin lama).
  Turunkan "Maks. klip per kelas" di sidebar bila perlu.
- Aplikasi ini eksplorasi akademik, bukan alat diagnosis medis.
