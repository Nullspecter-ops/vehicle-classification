import csv
import io
import json
import os
import time
import numpy as np
from PIL import Image
import streamlit as st

# ==========================================
# KONFIGURASI HALAMAN & PATH
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Jenis Kendaraan",
    page_icon="🚦",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(BASE_DIR, "Artifacts")

MODEL_SPECS = {
    "mobilenetv2": {
        "label": "MobileNetV2",
        "file": "mobilenetv2_vehicle.keras",
        "size": (224, 224),
        "desc": "Ringan & cepat (depthwise separable convolution)",
    },
    "inceptionv3": {
        "label": "InceptionV3",
        "file": "inceptionv3_vehicle.keras",
        "size": (299, 299),
        "desc": "Akurasi lebih tinggi (multi-scale Inception module)",
    },
}

DEFAULT_CLASSES = ["Bus", "Car", "Motorcycle", "Truck"]
CLASS_EMOJI = {
    "Bus": "🚌",
    "Car": "🚗",
    "Motorcycle": "🏍️",
    "Truck": "🚚",
}

MENU_OPTIONS = [
    "🏠 Beranda",
    "🔎 Klasifikasi & Hitung Kendaraan",
    "📊 Evaluasi & Perbandingan Model",
]

if "uap_menu" not in st.session_state:
    st.session_state["uap_menu"] = MENU_OPTIONS[0]


def go_to(page: str):
    st.session_state["uap_menu"] = page


# ==========================================
# HELPER RINGAN (TANPA IMPORT TENSORFLOW)
# ==========================================
def load_json(filename: str):
    path = os.path.join(ART_DIR, filename)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_class_names():
    data = load_json("class_names.json")
    return data if isinstance(data, list) and data else DEFAULT_CLASSES


def file_size_mb(filename: str):
    path = os.path.join(ART_DIR, filename)
    return os.path.getsize(path) / (1024 * 1024) if os.path.isfile(path) else None


def check_Artifacts():
    required = [
        "mobilenetv2_vehicle.keras",
        "inceptionv3_vehicle.keras",
        "class_names.json",
        "model_comparison.json",
        "dataset_distribution.png",
        "training_curves.png",
        "confusion_matrices.png",
    ]
    rows = []
    ready_count = 0
    for fname in required:
        sz = file_size_mb(fname)
        exists = sz is not None
        if exists:
            ready_count += 1
        rows.append((fname, exists, f"{sz:.2f} MB" if exists else "-"))
    return rows, ready_count, len(required)


# ==========================================
# LOAD MODEL (LAZY IMPORT + CACHE)
# ==========================================
@st.cache_resource
def load_keras_model(model_key: str):
    import tensorflow as tf

    spec = MODEL_SPECS[model_key]
    model_path = os.path.join(ART_DIR, spec["file"])
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
    return tf.keras.models.load_model(model_path)


def predict_pil(img: Image.Image, model_key: str, class_names: list):
    spec = MODEL_SPECS[model_key]
    model = load_keras_model(model_key)
    resized = img.convert("RGB").resize(spec["size"])
    # Model sudah memiliki layer Rescaling(1/127.5, offset=-1) di dalamnya
    arr = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)

    t0 = time.perf_counter()
    probs = model.predict(arr, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    return {
        "label": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probs": {cls: float(probs[i]) for i, cls in enumerate(class_names)},
        "latency_ms": elapsed_ms,
    }


def render_prob_bars(probs: dict):
    ordered = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    for cls, p in ordered:
        emoji = CLASS_EMOJI.get(cls, "🔹")
        st.progress(min(max(p, 0.0), 1.0), text=f"{emoji} **{cls}** — {p * 100:.2f}%")


# ==========================================
# SIDEBAR
# ==========================================
class_names = get_class_names()
comparison = load_json("model_comparison.json")
art_rows, ready_count, total_count = check_Artifacts()

st.sidebar.title("🚦 Traffic Classifier")
st.sidebar.caption("MobileNetV2 vs InceptionV3")
menu = st.sidebar.radio("Navigasi:", MENU_OPTIONS, key="uap_menu")

st.sidebar.divider()
if ready_count == total_count:
    st.sidebar.success(f"Artefak lengkap ({ready_count}/{total_count})")
else:
    st.sidebar.warning(f"Artefak tersedia: {ready_count}/{total_count}")

st.sidebar.caption("Kelas: " + ", ".join(class_names))

# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if menu == "🏠 Beranda":
    st.title("Klasifikasi Jenis Kendaraan untuk Pemantauan Lalu Lintas")
    st.markdown(
        "Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan citra kendaraan menjadi "
        "**Bus, Car, Motorcycle, dan Truck** sekaligus membandingkan performa arsitektur "
        "*Transfer Learning* **MobileNetV2** dan **InceptionV3**."
    )

    m_acc = (
        f"{comparison['models']['mobilenetv2']['test_accuracy'] * 100:.2f}%"
        if comparison and "models" in comparison and "mobilenetv2" in comparison["models"]
        else "92.83%"
    )
    i_acc = (
        f"{comparison['models']['inceptionv3']['test_accuracy'] * 100:.2f}%"
        if comparison and "models" in comparison and "inceptionv3" in comparison["models"]
        else "94.00%"
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Jumlah Kelas", f"{len(class_names)} Kelas", "Bus · Car · Motor · Truck")
    with k2:
        with st.container(border=True):
            st.metric("Dataset Seimbang", "6.000", "1.500 gambar / kelas")
    with k3:
        with st.container(border=True):
            st.metric("Akurasi MobileNetV2", m_acc, "Input 224×224")
    with k4:
        with st.container(border=True):
            st.metric("Akurasi InceptionV3", i_acc, "Input 299×299")

    st.subheader("Mulai Eksplorasi")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### 🔎 Klasifikasi & Hitung Kendaraan")
            st.write(
                "Uji satu foto kendaraan dengan perbandingan langsung 2 model, "
                "atau unggah banyak foto sekaligus untuk menghitung distribusi jenis kendaraan."
            )
            st.button(
                "Buka Halaman Prediksi →",
                on_click=go_to,
                args=("🔎 Klasifikasi & Hitung Kendaraan",),
                type="primary",
                use_container_width=True,
            )
    with c2:
        with st.container(border=True):
            st.markdown("### 📊 Evaluasi & Perbandingan Model")
            st.write(
                "Lihat metrik *test set*, performa per kelas, distribusi dataset, "
                "kurva *training* dua tahap, dan *confusion matrix*."
            )
            st.button(
                "Lihat Hasil Evaluasi →",
                on_click=go_to,
                args=("📊 Evaluasi & Perbandingan Model",),
                use_container_width=True,
            )

    with st.expander("📦 Status File Artefak"):
        lines = [
            "| File | Status | Ukuran |",
            "| :--- | :--- | ---: |",
        ]
        for fname, exists, sz in art_rows:
            lines.append(f"| `{fname}` | {'✅ Tersedia' if exists else '❌ Belum Ada'} | {sz} |")
        st.markdown("\n".join(lines))

# ==========================================
# HALAMAN 2: KLASIFIKASI & HITUNG KENDARAAN
# ==========================================
elif menu == "🔎 Klasifikasi & Hitung Kendaraan":
    st.header("🔎 Klasifikasi & Hitung Jenis Kendaraan")
    st.caption("Unggah foto dengan 1 kendaraan dominan untuk hasil klasifikasi paling akurat.")

    tab_single, tab_batch = st.tabs([
        "1 Gambar & Bandingkan Model",
        "Batch Upload (Hitung Arus Kendaraan)",
    ])

    with tab_single:
        mode = st.radio(
            "Pilih mode prediksi:",
            ["Bandingkan Keduanya (MobileNetV2 vs InceptionV3)", "InceptionV3 saja", "MobileNetV2 saja"],
            horizontal=True,
        )
        uploaded = st.file_uploader(
            "Unggah gambar kendaraan (JPG/JPEG/PNG)",
            type=["jpg", "jpeg", "png"],
            key="single_upload",
        )

        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            col_img, col_res = st.columns([1, 1.3])
            with col_img:
                st.image(img, caption=f"Preview: {uploaded.name}", use_container_width=True)

            with col_res:
                if st.button("🚀 Prediksi Sekarang", type="primary", use_container_width=True):
                    keys = (
                        ["mobilenetv2", "inceptionv3"]
                        if mode.startswith("Bandingkan")
                        else (["inceptionv3"] if "InceptionV3" in mode else ["mobilenetv2"])
                    )
                    try:
                        results = {}
                        for k in keys:
                            with st.spinner(f"Memproses dengan {MODEL_SPECS[k]['label']}..."):
                                results[k] = predict_pil(img, k, class_names)

                        cols = st.columns(len(keys))
                        for col, k in zip(cols, keys):
                            r = results[k]
                            emoji = CLASS_EMOJI.get(r["label"], "🔹")
                            with col:
                                with st.container(border=True):
                                    st.markdown(f"#### {MODEL_SPECS[k]['label']}")
                                    st.metric(
                                        "Prediksi",
                                        f"{emoji} {r['label']}",
                                        f"{r['confidence'] * 100:.2f}% confidence",
                                    )
                                    st.caption(f"Waktu inferensi: {r['latency_ms']:.0f} ms")
                                    render_prob_bars(r["probs"])

                        if len(keys) == 2:
                            if results["mobilenetv2"]["label"] == results["inceptionv3"]["label"]:
                                st.success(
                                    f"Kedua model sepakat: **{results['inceptionv3']['label']}**."
                                )
                            else:
                                st.warning(
                                    f"Prediksi berbeda — MobileNetV2: **{results['mobilenetv2']['label']}**, "
                                    f"InceptionV3: **{results['inceptionv3']['label']}**."
                                )
                    except Exception as e:
                        st.error(f"Gagal memuat model / memprediksi: {e}")

    with tab_batch:
        batch_model_label = st.selectbox(
            "Pilih model untuk klasifikasi massal:",
            ["InceptionV3 (Akurasi tertinggi)", "MobileNetV2 (Lebih ringan & cepat)"],
        )
        batch_key = "inceptionv3" if batch_model_label.startswith("InceptionV3") else "mobilenetv2"

        files = st.file_uploader(
            "Unggah beberapa foto kendaraan sekaligus",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_upload",
        )

        if files:
            st.info(f"{len(files)} gambar siap diproses dengan **{MODEL_SPECS[batch_key]['label']}**.")
            if st.button("🚦 Proses & Hitung Kendaraan", type="primary"):
                try:
                    counts = {c: 0 for c in class_names}
                    records = []
                    prog = st.progress(0.0, text="Memulai inferensi batch...")

                    for idx, f in enumerate(files):
                        im = Image.open(f).convert("RGB")
                        r = predict_pil(im, batch_key, class_names)
                        counts[r["label"]] += 1
                        records.append({
                            "file": f.name,
                            "prediksi": r["label"],
                            "confidence_%": round(r["confidence"] * 100, 2),
                            "latency_ms": round(r["latency_ms"], 1),
                        })
                        prog.progress(
                            (idx + 1) / len(files),
                            text=f"Memproses {idx + 1}/{len(files)}: {f.name}",
                        )
                    prog.empty()

                    st.subheader("Rekap Jumlah Kendaraan")
                    mcols = st.columns(len(class_names) + 1)
                    for col, cls in zip(mcols[:-1], class_names):
                        with col:
                            with st.container(border=True):
                                st.metric(f"{CLASS_EMOJI.get(cls, '')} {cls}", counts[cls])
                    with mcols[-1]:
                        with st.container(border=True):
                            st.metric("Total", len(records))

                    st.markdown("**Proporsi Kelas**")
                    for cls in class_names:
                        ratio = counts[cls] / len(records) if records else 0.0
                        st.progress(ratio, text=f"{CLASS_EMOJI.get(cls, '')} **{cls}**: {counts[cls]} ({ratio * 100:.1f}%)")

                    st.markdown("**Detail per Gambar**")
                    md_lines = [
                        "| File | Prediksi | Confidence | Waktu (ms) |",
                        "| :--- | :--- | ---: | ---: |",
                    ]
                    for rec in records:
                        md_lines.append(
                            f"| `{rec['file']}` | {rec['prediksi']} | {rec['confidence_%']:.2f}% | {rec['latency_ms']:.1f} |"
                        )
                    st.markdown("\n".join(md_lines))

                    buf = io.StringIO()
                    writer = csv.DictWriter(buf, fieldnames=["file", "prediksi", "confidence_%", "latency_ms"])
                    writer.writeheader()
                    writer.writerows(records)
                    st.download_button(
                        "⬇️ Unduh Rekap CSV",
                        data=buf.getvalue(),
                        file_name=f"rekap_kendaraan_{batch_key}.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Gagal memproses batch: {e}")

# ==========================================
# HALAMAN 3: EVALUASI & PERBANDINGAN MODEL
# ==========================================
elif menu == "📊 Evaluasi & Perbandingan Model":
    st.header("📊 Evaluasi & Perbandingan Model")

    if not comparison or "models" not in comparison:
        st.warning("File `Artifacts/model_comparison.json` belum ditemukan.")
    else:
        ds = comparison.get("dataset", {})
        if ds:
            rem = ds.get("removed", {})
            spl = ds.get("split", {})
            st.markdown(
                f"**Sumber Dataset:** `{ds.get('source', '-')}`  \n"
                f"**Pembersihan & Balancing:** {ds.get('raw_4class_total', '-')} mentah → "
                f"{rem.get('dark_or_blank', 0)} gelap/polos dibuang → "
                f"**{ds.get('balanced_total', '-')} gambar seimbang** ({ds.get('balanced_per_class', '-')}/kelas)  \n"
                f"**Split (80/10/10):** Train `{spl.get('train', '-')}` · "
                f"Val `{spl.get('val', '-')}` · Test `{spl.get('test', '-')}`"
            )

        st.subheader("Perbandingan Metrik Keseluruhan (Test Set)")
        table_lines = [
            "| Model | Input | Accuracy | Macro F1 | Params | Ukuran File | Waktu Train | Inferensi/img* | Bobot Terbaik |",
            "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for k in ["mobilenetv2", "inceptionv3"]:
            m = comparison["models"].get(k)
            if not m:
                continue
            table_lines.append(
                f"| **{m['name']}** | {m['input_size'][0]}×{m['input_size'][1]} "
                f"| {m['test_accuracy'] * 100:.2f}% | {m['macro_f1'] * 100:.2f}% "
                f"| {m['total_params'] / 1e6:.2f} M | {m['model_size_mb']} MB "
                f"| {m['train_time_sec']} dtk | {m['inference_ms_per_img_gpu_batch']} ms "
                f"| {m['selected_stage']} |"
            )
        st.markdown("\n".join(table_lines))
        st.caption("*Waktu inferensi per gambar diukur secara batch pada GPU saat evaluasi di notebook.")

        st.subheader("Metrik per Kelas")
        pcols = st.columns(2)
        for col, k in zip(pcols, ["mobilenetv2", "inceptionv3"]):
            m = comparison["models"].get(k)
            if not m:
                continue
            rep = m.get("classification_report", {})
            with col:
                st.markdown(f"**{m['name']}**")
                clines = [
                    "| Kelas | Precision | Recall | F1-Score | Support |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
                for cls in class_names:
                    cr = rep.get(cls, {})
                    clines.append(
                        f"| {cls} | {cr.get('precision', 0) * 100:.2f}% "
                        f"| {cr.get('recall', 0) * 100:.2f}% "
                        f"| {cr.get('f1-score', 0) * 100:.2f}% "
                        f"| {int(cr.get('support', 0))} |"
                    )
                st.markdown("\n".join(clines))

    st.divider()
    t_cm, t_curve, t_dist = st.tabs([
        "Confusion Matrix",
        "Training Curves",
        "Distribusi Dataset",
    ])

    img_map = [
        (t_cm, "confusion_matrices.png", "Perbandingan Confusion Matrix pada Test Set (n=600)"),
        (t_curve, "training_curves.png", "Kurva Accuracy & Loss — Stage 1 (Freeze) & Stage 2 (Fine-Tune)"),
        (t_dist, "dataset_distribution.png", "Distribusi Data Sebelum & Sesudah Pembersihan / Balancing"),
    ]
    for tab, fname, cap in img_map:
        with tab:
            fpath = os.path.join(ART_DIR, fname)
            if os.path.isfile(fpath):
                st.image(fpath, caption=cap, use_container_width=True)
            else:
                st.warning(f"Gambar `Artifacts/{fname}` belum ditemukan.")
