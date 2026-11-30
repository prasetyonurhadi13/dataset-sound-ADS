"""Dashboard Streamlit: Analisis Heartbeat Sounds dengan MFCC + DTW.

Jalankan lokal:  streamlit run app.py
Data: taruh file .wav di folder `data/` (lihat README.md / prepare_sample.py).
"""
import io
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
from numba import njit
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------- konfigurasi
# Parameter sama dengan notebook agar hasilnya konsisten.
SR = 4000
BAND_HZ = (25, 400)
MAX_SEC = 5.0
N_FFT, HOP = 256, 64
N_MELS, N_MFCC = 20, 13
FMIN, FMAX = 20, 800
CLASS_ORDER = ["normal", "murmur", "extrahls", "extrastole", "artifact"]
APP_DIR = Path(__file__).resolve().parent

DESC = {
    "normal": "S1 (lub) dan S2 (dub) jelas, ritme teratur.",
    "murmur": "Desis akibat turbulensi aliran darah di antara S1-S2.",
    "extrahls": "Ada bunyi jantung tambahan (mis. gallop S3/S4).",
    "extrastole": "Denyut prematur sehingga ritme tidak teratur.",
    "artifact": "Bukan detak jantung (gesekan, suara sekitar).",
}

st.set_page_config(page_title="Heartbeat DTW Explorer", page_icon="🫀", layout="wide")


# ----------------------------------------------------------------- DTW (sama dengan notebook)
@njit(cache=True)
def accumulate_cost(C, radius):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    r = radius
    if r >= 0:
        need = int(np.ceil(max(n / m, m / n)))
        if r < need:
            r = need
    for i in range(1, n + 1):
        if r >= 0:
            c = int(round(i * m / n))
            lo = max(1, c - r)
            hi = min(m, c + r)
        else:
            lo = 1
            hi = m
        for j in range(lo, hi + 1):
            best = min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
            D[i, j] = C[i - 1, j - 1] + best
    return D


def dtw_distance(A, B, radius=-1):
    D = accumulate_cost(cdist(A, B), radius)
    return D[-1, -1] / (A.shape[0] + B.shape[0])


def dtw_path(A, B, radius=-1):
    D = accumulate_cost(cdist(A, B), radius)
    i, j = A.shape[0], B.shape[0]
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        cand = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(cand, key=lambda t: t[0])
        path.append((i - 1, j - 1))
    return np.array(path[::-1]), D


# ----------------------------------------------------------------- preprocessing & fitur
def preprocess_signal(y):
    y = y - np.mean(y)
    sos = butter(4, list(BAND_HZ), btype="band", fs=SR, output="sos")
    y = sosfiltfilt(sos, y)
    n = int(MAX_SEC * SR)
    if len(y) > n:
        cs = np.concatenate([[0.0], np.cumsum(np.abs(y))])
        s = int(np.argmax(cs[n:] - cs[:-n]))
        y = y[s:s + n]
    return y / (np.max(np.abs(y)) + 1e-9)


def mfcc_cmvn(y):
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP,
                             n_mels=N_MELS, fmin=FMIN, fmax=FMAX).T
    return (M - M.mean(0)) / (M.std(0) + 1e-9)


def load_signal(source):
    y, _ = librosa.load(source, sr=SR, mono=True)
    return y


@st.cache_data(show_spinner=False)
def clip_arrays(path):
    y = preprocess_signal(load_signal(path))
    return y, mfcc_cmvn(y)


def parse_label(name):
    stem = Path(name).stem
    if "unlabel" in stem.lower():
        return "unlabelled"
    if "__" in stem:
        return stem.split("__")[0].lower().split("_")[0]
    return "unknown"


# ----------------------------------------------------------------- data
def find_data_dir():
    env = os.environ.get("HEARTBEAT_DIR")
    for cand in [env, APP_DIR / "data", APP_DIR / "sample_data"]:
        if cand and Path(cand).exists() and any(Path(cand).rglob("*.wav")):
            return Path(cand)
    return None


@st.cache_data(show_spinner="Membaca daftar file...")
def build_index(data_dir, max_per_class, seed=42):
    rows = []
    for p in sorted(Path(data_dir).rglob("*.wav")):
        lab = parse_label(p.name)
        if lab in CLASS_ORDER:
            try:
                dur = sf.info(str(p)).duration
            except Exception:
                continue
            rows.append(dict(path=str(p), file=p.name, label=lab, duration=dur))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = pd.concat([g.sample(min(len(g), max_per_class), random_state=seed)
                    for _, g in df.groupby("label")])
    df["label"] = pd.Categorical(df["label"], categories=CLASS_ORDER, ordered=True)
    df = df.sort_values(["label", "file"]).reset_index(drop=True)
    df["label"] = df["label"].astype(str)
    return df


@st.cache_data(show_spinner="Menghitung fitur MFCC...")
def all_feats(paths):
    return [clip_arrays(p)[1] for p in paths]


@st.cache_data(show_spinner="Menghitung matriks jarak DTW (sekali saja)...")
def distance_matrix(paths, radius):
    F = all_feats(paths)
    n = len(F)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_distance(F[i], F[j], radius)
    return D


def classical_mds(D, k=2):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0))


def knn_loo(D, y, k=1):
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1)[:, :k]
    out = []
    for i in range(len(y)):
        nb = y[idx[i]]
        vals, cnt = np.unique(nb, return_counts=True)
        best = vals[cnt == cnt.max()]
        out.append(nb[0] if nb[0] in best else best[0])
    return np.array(out)


# ----------------------------------------------------------------- plot helper
def fig_waveform(y, color="#0072B2"):
    t = np.arange(len(y)) / SR
    f = go.Figure(go.Scatter(x=t, y=y, mode="lines", line=dict(width=1, color=color)))
    f.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), title="Waveform (setelah preprocessing)",
                    xaxis_title="detik", yaxis_title="amplitudo")
    return f


def fig_spectrogram(y):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    keep = freqs <= 800
    f = go.Figure(go.Heatmap(z=S[keep], x=np.arange(S.shape[1]) * HOP / SR, y=freqs[keep],
                             colorscale="Magma", colorbar=dict(title="dB")))
    f.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Spektrogram (0-800 Hz)",
                    xaxis_title="detik", yaxis_title="Hz")
    return f


def fig_mfcc(M):
    f = go.Figure(go.Heatmap(z=M.T, x=np.arange(M.shape[0]) * HOP / SR, colorscale="RdBu_r",
                             zmid=0, zmin=-3, zmax=3, colorbar=dict(title="z")))
    f.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="MFCC (CMVN), baris bawah = c0",
                    xaxis_title="detik", yaxis_title="koefisien")
    return f


def show_clip(path, show_mfcc=True):
    y, M = clip_arrays(path)
    st.plotly_chart(fig_waveform(y), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(fig_spectrogram(y), width="stretch")
    if show_mfcc:
        c2.plotly_chart(fig_mfcc(M), width="stretch")


# ----------------------------------------------------------------- sidebar
st.title("🫀 Heartbeat Sounds Explorer")
st.caption("Analisis bunyi jantung dengan **MFCC + Dynamic Time Warping (DTW)** · "
           "dengarkan klip, lihat spektrogram, cari klip termirip, dan uji rekaman sendiri.")

data_dir = find_data_dir()
with st.sidebar:
    st.header("Pengaturan")
    max_per_class = st.slider("Maks. klip per kelas", 10, 60, 30, 5,
                              help="Makin besar makin lama menghitung matriks DTW (naik kuadratik).")
    radius_ui = st.slider("Pita Sakoe-Chiba (frame, 0 = penuh)", 0, 80, 0, 10,
                          help="Membatasi simpangan pelurusan. 1 frame = 16 ms. 0 berarti DTW penuh.")
    radius = -1 if radius_ui == 0 else radius_ui
    st.markdown("---")
    st.markdown("**Parameter tetap** (sama dengan notebook)\n\n"
                f"- Sampling rate {SR} Hz\n- Band-pass {BAND_HZ[0]}-{BAND_HZ[1]} Hz\n"
                f"- Jendela {MAX_SEC:.0f} detik\n- MFCC {N_MFCC} + CMVN")

if data_dir is None:
    st.error("Folder data tidak ditemukan. Taruh file `.wav` Heartbeat Sounds di folder `data/` "
             "(bisa dibuat dengan `python prepare_sample.py <folder_dataset>`), atau set variabel "
             "lingkungan `HEARTBEAT_DIR`. Lihat README.md.")
    st.stop()

df = build_index(str(data_dir), max_per_class)
if df.empty or df["label"].nunique() < 2:
    st.error("File .wav berlabel tidak cukup. Nama file harus berformat `kelas__id.wav`, "
             "mis. `normal__201101070538.wav`.")
    st.stop()

paths = tuple(df["path"])
y_lab = np.asarray(df["label"].tolist(), dtype=object)
classes = [c for c in CLASS_ORDER if c in set(y_lab)]

tabs = st.tabs(["📊 Ringkasan", "🎧 Jelajah klip", "🔎 Cari klip termirip", "🗺️ Peta MDS",
                "✅ Evaluasi", "⬆️ Uji rekaman sendiri"])

# ----------------------------------------------------------------- tab 1
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah klip dianalisis", len(df))
    c2.metric("Jumlah kelas", len(classes))
    c3.metric("Rata-rata durasi", f"{df['duration'].mean():.1f} detik")
    left, right = st.columns(2)
    cnt = df["label"].value_counts().reindex(classes).reset_index()
    cnt.columns = ["kelas", "jumlah"]
    left.plotly_chart(px.bar(cnt, x="kelas", y="jumlah", color="kelas", title="Jumlah klip per kelas")
                      .update_layout(showlegend=False, height=330), width="stretch")
    right.plotly_chart(px.box(df, x="label", y="duration", color="label",
                              category_orders={"label": classes}, title="Durasi rekaman per kelas (detik)")
                       .update_layout(showlegend=False, height=330, xaxis_title=""), width="stretch")
    st.subheader("Arti tiap kelas")
    st.table(pd.DataFrame({"kelas": classes, "keterangan": [DESC[c] for c in classes]}).set_index("kelas"))
    st.info("Data dipotong maksimal sejumlah klip per kelas (lihat sidebar). "
            "Kelas aslinya tidak seimbang, jadi evaluasi memakai balanced accuracy dan macro-F1.")

# ----------------------------------------------------------------- tab 2
with tabs[1]:
    c1, c2 = st.columns([1, 2])
    cls = c1.selectbox("Kelas", classes, key="cls_browse")
    sub = df[df["label"] == cls].reset_index(drop=True)
    pick = c2.selectbox("Klip", sub["file"], key="clip_browse")
    row = sub[sub["file"] == pick].iloc[0]
    st.caption(DESC[cls])
    st.audio(row["path"])
    show_clip(row["path"])
    st.markdown("**Cara membaca:** denyut tampak sebagai letupan energi periodik di waveform dan spektrogram. "
                "Murmur menambah energi di antara S1-S2; extrastole membuat jarak antar-denyut tidak seragam.")

# ----------------------------------------------------------------- tab 3
with tabs[2]:
    st.write("Pilih satu klip; DTW dihitung ke semua klip lain, lalu 5 klip terdekat ditampilkan "
             "lengkap dengan suaranya. Kelas prediksi = kelas tetangga terdekat (1-NN).")
    c1, c2 = st.columns([1, 2])
    cls_q = c1.selectbox("Kelas klip kueri", classes, key="cls_q")
    sub_q = df[df["label"] == cls_q].reset_index(drop=True)
    pick_q = c2.selectbox("Klip kueri", sub_q["file"], key="clip_q")
    qi = int(df.index[df["file"] == pick_q][0])
    D = distance_matrix(paths, radius)
    order = [j for j in np.argsort(D[qi]) if j != qi][:5]
    st.markdown("#### Klip kueri")
    st.audio(df.loc[qi, "path"])
    pred = df.loc[order[0], "label"]
    (st.success if pred == cls_q else st.warning)(
        f"Label sebenarnya: **{cls_q}** · Prediksi 1-NN: **{pred}**")
    st.markdown("#### 5 klip termirip (jarak DTW terkecil)")
    for rank, j in enumerate(order, 1):
        with st.container(border=True):
            a, b = st.columns([1, 2])
            a.markdown(f"**#{rank}** · `{df.loc[j, 'label']}`  \njarak DTW **{D[qi, j]:.3f}**  \n`{df.loc[j, 'file']}`")
            b.audio(df.loc[j, "path"])
    st.markdown("#### Pelurusan waktu (warping path) dengan tetangga terdekat")
    path_xy, Dm = dtw_path(clip_arrays(df.loc[qi, "path"])[1], clip_arrays(df.loc[order[0], "path"])[1], radius)
    fig = go.Figure(go.Heatmap(z=Dm[1:, 1:].T, colorscale="Viridis", colorbar=dict(title="biaya")))
    fig.add_trace(go.Scatter(x=path_xy[:, 0], y=path_xy[:, 1], mode="lines", name="jalur DTW",
                             line=dict(color="white", width=2)))
    m = max(path_xy[:, 0].max(), path_xy[:, 1].max())
    fig.add_trace(go.Scatter(x=[0, path_xy[:, 0].max()], y=[0, path_xy[:, 1].max()], mode="lines",
                             name="diagonal", line=dict(color="red", dash="dash")))
    fig.update_layout(height=420, xaxis_title="frame klip kueri", yaxis_title="frame tetangga terdekat",
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Jalur putih yang menjauhi diagonal merah menunjukkan DTW meregangkan/menekan waktu "
               "agar denyut kedua rekaman sejajar.")

# ----------------------------------------------------------------- tab 4
with tabs[3]:
    D = distance_matrix(paths, radius)
    emb = classical_mds(D)
    plot_df = df.assign(x=emb[:, 0], y=emb[:, 1])
    st.write("Proyeksi 2D dari matriks jarak DTW (classical MDS). Klik satu titik untuk memutar suaranya. "
             "Karena DTW bukan metrik sejati, proyeksi ini hanya pendekatan.")
    fig = px.scatter(plot_df, x="x", y="y", color="label", hover_name="file",
                     category_orders={"label": classes}, height=520)
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    fig.update_layout(xaxis_title="dimensi 1", yaxis_title="dimensi 2", legend_title="kelas")
    sel_idx = None
    try:
        ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                             key="mds_chart")
        pts = ev["selection"]["points"] if ev else []
        if pts:
            hit = plot_df[(np.isclose(plot_df["x"], pts[0]["x"])) & (np.isclose(plot_df["y"], pts[0]["y"]))]
            if len(hit):
                sel_idx = hit.index[0]
    except TypeError:
        st.plotly_chart(fig, width="stretch")
    if sel_idx is None:
        alt = st.selectbox("Atau pilih klip untuk diputar", plot_df["file"], key="mds_alt")
        sel_idx = int(plot_df.index[plot_df["file"] == alt][0])
    st.markdown(f"**Klip terpilih:** `{plot_df.loc[sel_idx, 'file']}` · kelas **{plot_df.loc[sel_idx, 'label']}**")
    st.audio(plot_df.loc[sel_idx, "path"])

# ----------------------------------------------------------------- tab 5
with tabs[4]:
    D = distance_matrix(paths, radius)
    pred_dtw = knn_loo(D, y_lab, 1)
    F = all_feats(paths)
    Xs = np.array([np.r_[f.mean(0), f.std(0)] for f in F])
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    pred_stat = cross_val_predict(pipe, Xs, y_lab, cv=LeaveOneOut())
    maj = np.full(len(y_lab), pd.Series(y_lab).mode()[0])

    def sc(p):
        return dict(accuracy=float((p == y_lab).mean()),
                    balanced_acc=float(balanced_accuracy_score(y_lab, p)),
                    macro_f1=float(f1_score(y_lab, p, average="macro", zero_division=0)))

    tbl = pd.DataFrame({"Tebak mayoritas": sc(maj), "DTW 1-NN (LOO)": sc(pred_dtw),
                        "Statistik MFCC 1-NN (LOO)": sc(pred_stat)}).T.round(3)
    st.subheader("Perbandingan metode (Leave-One-Out)")
    st.dataframe(tbl, width="stretch")
    cm = confusion_matrix(y_lab, pred_dtw, labels=classes)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig = px.imshow(cmn, x=classes, y=classes, text_auto=".0%", color_continuous_scale="Blues",
                    zmin=0, zmax=1, labels=dict(x="prediksi", y="sebenarnya", color="recall"),
                    title="Confusion matrix DTW 1-NN (proporsi per baris)")
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch")
    rec = pd.Series(np.diag(cmn), index=classes)
    off = cm.astype(float)
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    st.markdown(f"- Kelas paling mudah dikenali: **{rec.idxmax()}** (recall {rec.max():.2f})\n"
                f"- Kelas paling sulit dikenali: **{rec.idxmin()}** (recall {rec.min():.2f})\n"
                f"- Kesalahan terbanyak: **{classes[i]} → {classes[j]}** ({int(off[i, j])} klip)")
    st.caption("Skor LOO dapat terlalu optimis bila ada rekaman dari subjek/sesi yang sama. "
               "Angka di sini adalah eksplorasi, bukan alat diagnosis.")

# ----------------------------------------------------------------- tab 6
with tabs[5]:
    st.write("Unggah rekaman `.wav` sendiri (mis. hasil rekam detak jantung). Aplikasi menghitung DTW ke semua "
             "klip referensi dan memprediksi kelasnya dengan 1-NN. **Ini bukan alat diagnosis medis.**")
    up = st.file_uploader("File WAV", type=["wav"])
    if up is not None:
        raw = up.getvalue()
        st.audio(raw)
        try:
            yq = preprocess_signal(load_signal(io.BytesIO(raw)))
            if len(yq) < SR:
                st.warning("Rekaman terlalu pendek (< 1 detik) untuk dianalisis.")
                st.stop()
            Mq = mfcc_cmvn(yq)
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
            st.stop()
        F = all_feats(paths)
        dists = np.array([dtw_distance(Mq, f, radius) for f in F])
        order = np.argsort(dists)[:5]
        votes = df.loc[order[:3], "label"].value_counts()
        pred = df.loc[order[0], "label"]
        st.success(f"Prediksi 1-NN: **{pred}**  ·  suara terdekat bergaya **{DESC[pred].lower()}**")
        st.caption(f"Voting 3 tetangga terdekat: {', '.join(f'{k} ({v})' for k, v in votes.items())}")
        st.plotly_chart(fig_waveform(yq), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig_spectrogram(yq), width="stretch")
        c2.plotly_chart(fig_mfcc(Mq), width="stretch")
        st.markdown("#### Referensi termirip")
        for rank, j in enumerate(order, 1):
            with st.container(border=True):
                a, b = st.columns([1, 2])
                a.markdown(f"**#{rank}** · `{df.loc[j, 'label']}`  \njarak DTW **{dists[j]:.3f}**")
                b.audio(df.loc[j, "path"])
        cls_d = pd.DataFrame({"kelas": df["label"], "jarak": dists}).groupby("kelas")["jarak"].min().reindex(classes)
        st.plotly_chart(px.bar(cls_d.reset_index(), x="kelas", y="jarak", color="kelas",
                               title="Jarak DTW minimum ke tiap kelas (makin kecil makin mirip)")
                        .update_layout(showlegend=False, height=330), width="stretch")
