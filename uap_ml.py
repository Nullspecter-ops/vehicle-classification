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
REPO_URL = "https://github.com/Nullspecter-ops/vehicle-classification"
DATASET_URL = "https://universe.roboflow.com/paul-guerrie-tang1/vehicle-classification-eapcd"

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


def render_html(raw: str):
    """Render HTML tanpa indentasi agar tidak terbaca sebagai code block Markdown."""
    cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def fmt_int(val) -> str:
    try:
        return f"{int(val):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


# ==========================================
# CUSTOM CSS
# ==========================================
def inject_css():
    render_html(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(17, 24, 39, 0.58);
            border-color: rgba(148, 163, 184, 0.18) !important;
            border-radius: 14px;
        }
        button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #0284C7 0%, #4F46E5 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(14, 165, 233, 0.28) !important;
        }
        button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"] {
            border-radius: 10px !important;
            border-color: rgba(148, 163, 184, 0.28) !important;
            transition: border-color 0.15s ease, background 0.15s ease !important;
        }
        button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover {
            border-color: rgba(56, 189, 248, 0.6) !important;
            color: #E0F2FE !important;
        }

        /* Sidebar brand */
        .sb-brand {
            background: linear-gradient(145deg, rgba(14,165,233,0.16), rgba(79,70,229,0.14));
            border: 1px solid rgba(56,189,248,0.28);
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        .sb-brand-title {
            font-size: 1.18rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0 0 2px 0;
        }
        .sb-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
        }
        .cls-chip {
            font-size: 0.74rem;
            color: #CBD5E1;
            background: rgba(148,163,184,0.12);
            border: 1px solid rgba(148,163,184,0.18);
            padding: 3px 9px;
            border-radius: 999px;
        }

        /* Hero banner */
        .hero-box {
            background: linear-gradient(135deg, rgba(14,165,233,0.16) 0%, rgba(79,70,229,0.14) 55%, rgba(15,23,42,0.88) 100%);
            border: 1px solid rgba(56,189,248,0.28);
            border-radius: 18px;
            padding: 28px 30px;
            margin-bottom: 20px;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56,189,248,0.12);
            border: 1px solid rgba(56,189,248,0.32);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 12px;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.18;
            color: #F8FAFC;
            margin: 0 0 10px 0;
        }
        .hero-sub {
            font-size: 0.96rem;
            line-height: 1.55;
            color: #CBD5E1;
            margin: 0;
            max-width: 780px;
        }

        /* KPI cards */
        .kpi-card {
            background: rgba(17,24,39,0.75);
            border: 1px solid rgba(148,163,184,0.18);
            border-radius: 14px;
            padding: 18px 20px;
            transition: transform 0.16s ease, border-color 0.16s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(56,189,248,0.48);
        }
        .kpi-card.winner {
            border-color: rgba(16,185,129,0.45);
            background: linear-gradient(160deg, rgba(16,185,129,0.11), rgba(17,24,39,0.82));
        }
        .kpi-card.compact {
            padding: 14px 16px;
        }
        .kpi-label {
            font-size: 0.8rem;
            color: #94A3B8;
            margin-bottom: 6px;
        }
        .kpi-val {
            font-size: 1.92rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.12;
        }
        .kpi-card.compact .kpi-val {
            font-size: 1.65rem;
        }
        .kpi-chip {
            display: inline-block;
            margin-top: 10px;
            font-size: 0.74rem;
            font-weight: 500;
            color: #CBD5E1;
            background: rgba(148,163,184,0.13);
            padding: 3px 10px;
            border-radius: 999px;
        }
        .kpi-card.winner .kpi-chip {
            color: #34D399;
            background: rgba(16,185,129,0.16);
        }

        /* Section headers & equal-height nav cards */
        .sec-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 22px 0 10px 0;
        }
        .nav-card-body {
            min-height: 112px;
        }
        .nav-card-title {
            font-size: 1.24rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 8px 0;
        }
        .nav-card-desc {
            font-size: 0.91rem;
            line-height: 1.5;
            color: #CBD5E1;
            margin: 0 0 14px 0;
        }

        /* Mini cards (pipeline & F1 per class) */
        .mini-card {
            background: rgba(17,24,39,0.68);
            border: 1px solid rgba(148,163,184,0.16);
            border-radius: 13px;
            padding: 15px 16px;
            min-height: 102px;
        }
        .mini-card.top-class {
            border-color: rgba(16,185,129,0.42);
            background: linear-gradient(160deg, rgba(16,185,129,0.09), rgba(17,24,39,0.75));
        }
        .step-num {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #38BDF8;
            margin-bottom: 4px;
        }
        .step-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0 0 4px 0;
        }
        .f1-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
            margin: 2px 0 4px 0;
        }
        .step-desc {
            font-size: 0.8rem;
            color: #94A3B8;
            margin: 0;
        }

        /* Prediction result header */
        .pred-head {
            margin-bottom: 14px;
        }
        .pred-model-tag {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #38BDF8;
            margin-bottom: 6px;
        }
        .pred-label {
            font-size: 1.85rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
            margin-bottom: 10px;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 7px;
        }
        .conf-pill {
            font-size: 0.76rem;
            font-weight: 600;
            color: #34D399;
            background: rgba(16,185,129,0.14);
            border: 1px solid rgba(16,185,129,0.3);
            padding: 3px 10px;
            border-radius: 999px;
        }
        .lat-pill {
            font-size: 0.76rem;
            color: #CBD5E1;
            background: rgba(148,163,184,0.12);
            border: 1px solid rgba(148,163,184,0.2);
            padding: 3px 10px;
            border-radius: 999px;
        }

        /* Footer */
        .app-footer {
            margin-top: 26px;
            padding-top: 14px;
            border-top: 1px solid rgba(148,163,184,0.15);
            font-size: 0.8rem;
            color: #64748B;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }
        .app-footer a {
            color: #38BDF8;
            text-decoration: none;
        }
        .app-footer a:hover {
            text-decoration: underline;
        }

        @media (max-width: 900px) {
            .nav-card-body { min-height: auto; }
            .mini-card { min-height: auto; margin-bottom: 8px; }
            .kpi-card { margin-bottom: 8px; }
            .hero-title { font-size: 1.55rem; }
        }
        </style>
        """
    )


inject_css()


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


def render_footer():
    render_html(
        f"""
        <div class="app-footer">
            <span>© 2026 Muhammad Rifqi Amiluddin · Laboratorium Informatika UMM</span>
            <span>
                <a href="{REPO_URL}" target="_blank">GitHub Repository</a> ·
                <a href="{DATASET_URL}" target="_blank">Dataset Roboflow v11</a>
            </span>
        </div>
        """
    )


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

with st.sidebar:
    render_html(
        """
        <div class="sb-brand">
            <div class="sb-brand-title">🚦 Traffic Classifier</div>
            <p class="sb-brand-sub">MobileNetV2 vs InceptionV3 · UAP ML</p>
        </div>
        """
    )

    menu = st.radio("Navigasi", MENU_OPTIONS, key="uap_menu")

    st.divider()
    if ready_count == total_count:
        st.success(f"Artefak lengkap ({ready_count}/{total_count})")
    else:
        st.warning(f"Artefak tersedia: {ready_count}/{total_count}")

    chips_html = "".join(
        f'<span class="cls-chip">{CLASS_EMOJI.get(c, "🔹")} {c}</span>'
        for c in class_names
    )
    render_html(
        f"""
        <div style="font-size:0.76rem;color:#94A3B8;margin-top:4px;">Kelas target:</div>
        <div class="chip-row">{chips_html}</div>
        """
    )

    st.divider()
    st.caption("Dataset: Roboflow Universe (v11)")
    st.link_button("Lihat Repo GitHub", REPO_URL, use_container_width=True)


# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if menu == MENU_OPTIONS[0]:
    ds = comparison.get("dataset", {}) if comparison else {}
    models_data = comparison.get("models", {}) if comparison else {}
    m_info = models_data.get("mobilenetv2", {})
    i_info = models_data.get("inceptionv3", {})

    m_acc_val = m_info.get("test_accuracy", 0.9283)
    i_acc_val = i_info.get("test_accuracy", 0.94)
    m_params_m = m_info.get("total_params", 2263108) / 1e6
    i_params_m = i_info.get("total_params", 21810980) / 1e6
    diff_pp = (i_acc_val - m_acc_val) * 100

    raw_total = fmt_int(ds.get("raw_4class_total", 13933))
    dark_removed = fmt_int(ds.get("removed", {}).get("dark_or_blank", 52))
    bal_total = fmt_int(ds.get("balanced_total", 6000))
    bal_per_cls = fmt_int(ds.get("balanced_per_class", 1500))

    render_html(
        """
        <div class="hero-box">
            <div class="hero-badge">UAP Pembelajaran Mesin · Transfer Learning</div>
            <h1 class="hero-title">Klasifikasi Jenis Kendaraan untuk Pemantauan Lalu Lintas</h1>
            <p class="hero-sub">
                Aplikasi web berbasis <b>Streamlit</b> untuk mengklasifikasikan citra kendaraan menjadi
                <b>Bus, Car, Motorcycle, dan Truck</b> sekaligus membandingkan performa arsitektur
                <i>Transfer Learning</i> <b>MobileNetV2</b> dan <b>InceptionV3</b>.
            </p>
        </div>
        """
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Jumlah Kelas</div>
                <div class="kpi-val">{len(class_names)} Kelas</div>
                <span class="kpi-chip">Bus · Car · Motor · Truck</span>
            </div>
            """
        )
    with k2:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Dataset Seimbang</div>
                <div class="kpi-val">{bal_total}</div>
                <span class="kpi-chip">{bal_per_cls} gambar / kelas</span>
            </div>
            """
        )
    with k3:
        render_html(
            f"""
            <div class="kpi-card{' winner' if m_acc_val > i_acc_val else ''}">
                <div class="kpi-label">Akurasi MobileNetV2</div>
                <div class="kpi-val">{m_acc_val * 100:.2f}%</div>
                <span class="kpi-chip">Input 224×224 · {m_params_m:.2f}M param</span>
            </div>
            """
        )
    with k4:
        render_html(
            f"""
            <div class="kpi-card{' winner' if i_acc_val >= m_acc_val else ''}">
                <div class="kpi-label">Akurasi InceptionV3</div>
                <div class="kpi-val">{i_acc_val * 100:.2f}%</div>
                <span class="kpi-chip">Terbaik · +{abs(diff_pp):.2f}% vs MobileNetV2</span>
            </div>
            """
        )

    render_html('<div class="sec-title">Mulai Eksplorasi</div>')
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            render_html(
                """
                <div class="nav-card-body">
                    <div class="nav-card-title">🔎 Klasifikasi & Hitung Kendaraan</div>
                    <p class="nav-card-desc">
                        Uji satu foto kendaraan dengan perbandingan langsung 2 model, atau unggah
                        banyak foto sekaligus untuk menghitung distribusi jenis kendaraan dan ekspor CSV.
                    </p>
                </div>
                """
            )
            st.button(
                "Buka Halaman Prediksi →",
                on_click=go_to,
                args=(MENU_OPTIONS[1],),
                type="primary",
                use_container_width=True,
            )
    with c2:
        with st.container(border=True):
            render_html(
                """
                <div class="nav-card-body">
                    <div class="nav-card-title">📊 Evaluasi & Perbandingan Model</div>
                    <p class="nav-card-desc">
                        Telusuri metrik <i>test set</i>, performa per kelas, distribusi dataset,
                        kurva <i>training</i> dua tahap, dan <i>confusion matrix</i> kedua arsitektur.
                    </p>
                </div>
                """
            )
            st.button(
                "Lihat Hasil Evaluasi →",
                on_click=go_to,
                args=(MENU_OPTIONS[2],),
                use_container_width=True,
            )

    render_html('<div class="sec-title">Ringkasan Alur Sistem</div>')
    p1, p2, p3, p4 = st.columns(4)
    steps = [
        (p1, "01 · DATASET", f"{raw_total} Gambar Mentah", "Roboflow Universe v11 (4 kelas)"),
        (p2, "02 · CURATION", f"{bal_total} Data Seimbang", f"{dark_removed} gelap/polos dibuang · {bal_per_cls}/kelas"),
        (p3, "03 · TRAINING", "2-Stage Fine-Tuning", "MobileNetV2 vs InceptionV3"),
        (p4, "04 · DEPLOYMENT", "Streamlit Cloud", "Prediksi 1 foto & Batch CSV"),
    ]
    for col, num, title, desc in steps:
        with col:
            render_html(
                f"""
                <div class="mini-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <p class="step-desc">{desc}</p>
                </div>
                """
            )

    best_key = "inceptionv3" if i_acc_val >= m_acc_val else "mobilenetv2"
    best_info = models_data.get(best_key, {})
    best_name = best_info.get("name", MODEL_SPECS[best_key]["label"])
    best_rep = best_info.get("classification_report", {})
    best_cm = best_info.get("confusion_matrix", [])

    if best_rep:
        render_html(
            f'<div class="sec-title">Performa F1-Score per Kelas <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">(Model terbaik: {best_name})</span></div>'
        )
        f1_scores = [best_rep.get(cls, {}).get("f1-score", 0.0) for cls in class_names]
        max_f1 = max(f1_scores) if f1_scores else 0.0
        fcols = st.columns(len(class_names))
        for idx, (col, cls) in enumerate(zip(fcols, class_names)):
            cr = best_rep.get(cls, {})
            f1_pct = cr.get("f1-score", 0.0) * 100
            support = int(cr.get("support", 0))
            correct = (
                int(best_cm[idx][idx])
                if idx < len(best_cm) and idx < len(best_cm[idx])
                else None
            )
            note = (
                f"{correct} / {support} prediksi benar"
                if correct is not None and support
                else "Evaluasi test set"
            )
            top_cls = " top-class" if cr.get("f1-score", 0.0) == max_f1 and max_f1 > 0 else ""
            with col:
                render_html(
                    f"""
                    <div class="mini-card{top_cls}">
                        <div class="kpi-label">{CLASS_EMOJI.get(cls, "🔹")} {cls}</div>
                        <div class="f1-val">{f1_pct:.2f}%</div>
                        <p class="step-desc">{note}</p>
                    </div>
                    """
                )

    st.markdown("")
    with st.expander("📦 Status File Artefak"):
        lines = [
            "| File | Status | Ukuran |",
            "| :--- | :--- | ---: |",
        ]
        for fname, exists, sz in art_rows:
            lines.append(f"| `{fname}` | {'✅ Tersedia' if exists else '❌ Belum Ada'} | {sz} |")
        st.markdown("\n".join(lines))

    render_footer()


# ==========================================
# HALAMAN 2: KLASIFIKASI & HITUNG KENDARAAN
# ==========================================
elif menu == MENU_OPTIONS[1]:
    st.header("🔎 Klasifikasi & Hitung Jenis Kendaraan")
    st.caption("Unggah foto dengan 1 kendaraan dominan untuk hasil klasifikasi paling akurat.")

    tab_single, tab_batch = st.tabs([
        "1 Gambar & Bandingkan Model",
        "Batch Upload (Hitung Arus Kendaraan)",
    ])

    with tab_single:
        mode = st.radio(
            "Pilih mode prediksi:",
            [
                "Bandingkan Keduanya (MobileNetV2 vs InceptionV3)",
                "InceptionV3 saja",
                "MobileNetV2 saja",
            ],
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
                                    render_html(
                                        f"""
                                        <div class="pred-head">
                                            <div class="pred-model-tag">{MODEL_SPECS[k]['label']}</div>
                                            <div class="pred-label">{emoji} {r['label']}</div>
                                            <div class="pill-row">
                                                <span class="conf-pill">{r['confidence'] * 100:.2f}% confidence</span>
                                                <span class="lat-pill">⏱ {r['latency_ms']:.0f} ms</span>
                                            </div>
                                        </div>
                                        """
                                    )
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
            st.info(
                f"{len(files)} gambar siap diproses dengan **{MODEL_SPECS[batch_key]['label']}**."
            )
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

                    render_html('<div class="sec-title">Rekap Jumlah Kendaraan</div>')
                    mcols = st.columns(len(class_names) + 1)
                    for col, cls in zip(mcols[:-1], class_names):
                        with col:
                            render_html(
                                f"""
                                <div class="kpi-card compact">
                                    <div class="kpi-label">{CLASS_EMOJI.get(cls, "🔹")} {cls}</div>
                                    <div class="kpi-val">{counts[cls]}</div>
                                </div>
                                """
                            )
                    with mcols[-1]:
                        render_html(
                            f"""
                            <div class="kpi-card compact winner">
                                <div class="kpi-label">Total</div>
                                <div class="kpi-val">{len(records)}</div>
                            </div>
                            """
                        )

                    st.markdown("")
                    st.markdown("**Proporsi Kelas**")
                    for cls in class_names:
                        ratio = counts[cls] / len(records) if records else 0.0
                        st.progress(
                            ratio,
                            text=f"{CLASS_EMOJI.get(cls, '')} **{cls}**: {counts[cls]} ({ratio * 100:.1f}%)",
                        )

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
                    writer = csv.DictWriter(
                        buf,
                        fieldnames=["file", "prediksi", "confidence_%", "latency_ms"],
                    )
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

    render_footer()


# ==========================================
# HALAMAN 3: EVALUASI & PERBANDINGAN MODEL
# ==========================================
elif menu == MENU_OPTIONS[2]:
    st.header("📊 Evaluasi & Perbandingan Model")

    if not comparison or "models" not in comparison:
        st.warning("File `Artifacts/model_comparison.json` belum ditemukan.")
    else:
        ds = comparison.get("dataset", {})
        if ds:
            rem = ds.get("removed", {})
            spl = ds.get("split", {})
            d1, d2, d3, d4 = st.columns(4)
            ds_cards = [
                (d1, "SUMBER", "Roboflow v11", "vehicle-classification-eapcd"),
                (d2, "DATA MENTAH", fmt_int(ds.get("raw_4class_total", 0)), f"{fmt_int(rem.get('dark_or_blank', 0))} gelap/polos dibuang"),
                (d3, "DATA SEIMBANG", fmt_int(ds.get("balanced_total", 0)), f"{fmt_int(ds.get('balanced_per_class', 0))} gambar / kelas"),
                (d4, "SPLIT 80/10/10", f"{fmt_int(spl.get('train', 0))} train", f"Val {fmt_int(spl.get('val', 0))} · Test {fmt_int(spl.get('test', 0))}"),
            ]
            for col, tag, val, desc in ds_cards:
                with col:
                    render_html(
                        f"""
                        <div class="mini-card">
                            <div class="step-num">{tag}</div>
                            <div class="step-title" style="font-size:1.12rem;">{val}</div>
                            <p class="step-desc">{desc}</p>
                        </div>
                        """
                    )

        render_html('<div class="sec-title">Perbandingan Metrik Keseluruhan (Test Set)</div>')
        table_lines = [
            "| Model | Input | Accuracy | Macro F1 | Params | Ukuran File | Waktu Train | Inferensi/img* | Bobot Terbaik |",
            "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        slim_notes = []
        for k in ["mobilenetv2", "inceptionv3"]:
            m = comparison["models"].get(k)
            if not m:
                continue
            disk_mb = file_size_mb(MODEL_SPECS[k]["file"])
            json_mb = m.get("model_size_mb")
            if disk_mb is not None and json_mb is not None and abs(json_mb - disk_mb) > 1.0:
                size_str = f"{disk_mb:.2f} MB**"
                slim_notes.append(f"{m['name']}: {json_mb:.2f} MB → {disk_mb:.2f} MB tanpa optimizer")
            elif disk_mb is not None:
                size_str = f"{disk_mb:.2f} MB"
            else:
                size_str = f"{json_mb} MB"

            table_lines.append(
                f"| **{m['name']}** | {m['input_size'][0]}×{m['input_size'][1]} "
                f"| {m['test_accuracy'] * 100:.2f}% | {m['macro_f1'] * 100:.2f}% "
                f"| {m['total_params'] / 1e6:.2f} M | {size_str} "
                f"| {m['train_time_sec']} dtk | {m['inference_ms_per_img_gpu_batch']} ms "
                f"| {m['selected_stage']} |"
            )
        st.markdown("\n".join(table_lines))
        cap_text = "*Waktu inferensi per gambar diukur secara batch pada GPU saat evaluasi di notebook."
        if slim_notes:
            cap_text += "  \n**Ukuran file deployment (" + "; ".join(slim_notes) + ")."
        st.caption(cap_text)

        render_html('<div class="sec-title">Metrik per Kelas</div>')
        pcols = st.columns(2)
        for col, k in zip(pcols, ["mobilenetv2", "inceptionv3"]):
            m = comparison["models"].get(k)
            if not m:
                continue
            rep = m.get("classification_report", {})
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {m['name']}")
                    clines = [
                        "| Kelas | Precision | Recall | F1-Score | Support |",
                        "| :--- | ---: | ---: | ---: | ---: |",
                    ]
                    for cls in class_names:
                        cr = rep.get(cls, {})
                        clines.append(
                            f"| {CLASS_EMOJI.get(cls, '')} {cls} | {cr.get('precision', 0) * 100:.2f}% "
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

    render_footer()
