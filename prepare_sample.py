"""Buat folder `data/` ringan dari dataset Heartbeat Sounds asli.

Pemakaian:
    python prepare_sample.py <folder_dataset_hasil_download> [jumlah_per_kelas]

Contoh:
    python prepare_sample.py ~/.cache/kagglehub/datasets/kinguistics/heartbeat-sounds/versions/1 30

Tiap klip di-resample ke 4 kHz, dipotong maksimal 8 detik, disimpan 16-bit
(sekitar 60 KB/klip), dengan nama file asli dipertahankan karena label diambil dari nama file.
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

CLASSES = ["normal", "murmur", "extrahls", "extrastole", "artifact"]
SR, MAX_SEC, SEED = 4000, 8.0, 42


def label_of(name):
    stem = Path(name).stem
    if "unlabel" in stem.lower() or "__" not in stem:
        return None
    return stem.split("__")[0].lower().split("_")[0]


def main(src, per_class=30):
    src, out = Path(src), Path(__file__).resolve().parent / "data"
    rows = [dict(path=p, label=label_of(p.name)) for p in sorted(src.rglob("*.wav"))]
    df = pd.DataFrame(rows).dropna()
    df = df[df["label"].isin(CLASSES)]
    if df.empty:
        sys.exit(f"Tidak ada file berlabel di {src}. Pastikan folder berisi set_a / set_b.")
    out.mkdir(exist_ok=True)
    n = 0
    for lab, g in df.groupby("label"):
        for p in g.sample(min(len(g), per_class), random_state=SEED)["path"]:
            y, _ = librosa.load(p, sr=SR, mono=True, duration=MAX_SEC)
            if len(y) < SR:  # < 1 detik, lewati
                continue
            y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
            sf.write(out / p.name, y, SR, subtype="PCM_16")
            n += 1
        print(f"{lab:12s} -> {min(len(g), per_class)} klip")
    mb = sum(f.stat().st_size for f in out.glob("*.wav")) / 1e6
    print(f"Selesai: {n} file di {out} ({mb:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
