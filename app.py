import html
import io
import os
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
DATASET_KELAS_PATH = BASE_DIR / "dataset_kelas.csv"
DATASET_SPLIT_PATH = BASE_DIR / "dataset_split.csv"
RESULTS_CSV_PATH = BASE_DIR / "results.csv"
EVAL_KELAS_PATH = BASE_DIR / "evaluasi_per_kelas.csv"
RESULTS_PNG_PATH = BASE_DIR / "results.png"

GALLERY_ITEMS = [
    (
        "confusion_matrix.png",
        "Confusion Matrix",
        "Menampilkan jumlah prediksi benar dan salah tiap kelas dibanding label aktual sehingga pola salah klasifikasi terlihat jelas.",
    ),
    (
        "confusion_matrix_normalized.png",
        "Confusion Matrix (Ternormalisasi)",
        "Menampilkan proporsi akurasi (0-1) per kelas sehingga performa antar kelas dapat dibandingkan secara adil.",
    ),
    (
        "BoxP_curve.png",
        "Kurva Precision (BoxP)",
        "Menunjukkan tingkat ketepatan prediksi positif model pada setiap perubahan batas confidence threshold.",
    ),
    (
        "BoxR_curve.png",
        "Kurva Recall (BoxR)",
        "Menunjukkan proporsi objek penyakit daun yang berhasil ditemukan model pada berbagai nilai confidence threshold.",
    ),
    (
        "BoxF1_curve.png",
        "Kurva F1-Score (BoxF1)",
        "Menggambarkan keseimbangan antara Precision dan Recall untuk membantu memilih confidence threshold paling optimal.",
    ),
    (
        "BoxPR_curve.png",
        "Kurva Precision-Recall (BoxPR)",
        "Memperlihatkan hubungan Precision dan Recall yang menjadi dasar nilai mAP@0.50; kurva mendekati kanan atas menandakan model sangat baik.",
    ),
]

SVG_LEAF_LINE_LEFT = """
<svg width="72" height="72" viewBox="0 0 72 72" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 60C12 34 30 16 56 14C54 40 36 58 12 60Z"/>
  <path d="M12 60L46 24"/>
  <path d="M24 48L24 35M34 37L34 25M28 43L42 43"/>
</svg>
"""

SVG_LEAF_LINE_RIGHT = """
<svg width="64" height="64" viewBox="0 0 64 64" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
  <path d="M52 12C30 14 14 30 12 52C34 50 50 34 52 12Z"/>
  <path d="M52 12L22 42"/>
  <path d="M38 26L26 26M31 33L19 33M35 29L35 41"/>
</svg>
"""

SVG_SCAN_ICON = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
  <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
</svg>
"""

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    """Inject Deep Botanical Forest CSS aligned with the Plant Store App reference."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-forest-deep: #112D1E;
            --bg-forest-mid: #173D28;
            --card-surface: rgba(29, 71, 47, 0.80);
            --card-surface-strong: #1B442D;
            --nav-dock: #0D2417;
            --border-glass: rgba(255, 255, 255, 0.16);
            --border-strong: rgba(255, 255, 255, 0.28);
            --text-primary: #F4F7F4;
            --text-sage: #BDD3C3;
            --accent-white: #FFFFFF;
            --accent-gold: #E6BE4B;
            --accent-mint: #95D5B2;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 18% 0%, #1F5135 0%, var(--bg-forest-mid) 38%, var(--bg-forest-deep) 100%);
            color: var(--text-primary);
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .main .block-container {
            max-width: 900px;
            padding-top: 1rem;
            padding-bottom: 3rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }

        /* Curved Botanical Top Banner inspired by reference screen 1-2 */
        .botanical-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(145deg, #215739 0%, #163C27 100%);
            border: 1px solid var(--border-glass);
            border-radius: 22px 22px 34px 34px;
            padding: 1.35rem 1.3rem 1.4rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 14px 32px rgba(7, 20, 12, 0.32);
        }

        .hero-ornament-left {
            position: absolute;
            top: -10px;
            left: -10px;
            pointer-events: none;
            opacity: 0.9;
        }

        .hero-ornament-right {
            position: absolute;
            bottom: -10px;
            right: -8px;
            pointer-events: none;
            opacity: 0.9;
        }

        .hero-inner {
            position: relative;
            z-index: 2;
            display: flex;
            align-items: center;
            gap: 0.95rem;
        }

        .hero-badge-icon {
            width: 44px;
            height: 44px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: var(--accent-white);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--accent-mint);
            margin: 0 0 0.15rem 0;
        }

        .hero-title {
            font-size: 1.28rem;
            font-weight: 800;
            line-height: 1.2;
            color: var(--text-primary);
            margin: 0;
        }

        .hero-subtitle {
            font-size: 0.85rem;
            color: var(--text-sage);
            margin: 0.22rem 0 0 0;
        }

        /* Unified real card containers wrapping Streamlit widgets */
        [class*="st-key-card_"] {
            background: var(--card-surface);
            border: 1px solid var(--border-glass) !important;
            border-radius: 20px !important;
            padding: 1.05rem 1.15rem !important;
            box-shadow: 0 10px 26px rgba(6, 18, 11, 0.24);
            margin-bottom: 0.95rem;
            backdrop-filter: blur(8px);
        }

        .card-head {
            margin-bottom: 0.65rem;
            padding-bottom: 0.55rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.10);
        }

        .card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0;
        }

        .card-sub {
            font-size: 0.82rem;
            color: var(--text-sage);
            margin: 0.18rem 0 0 0;
        }

        /* Segmented Navigation Dock & Pills */
        div[data-testid="stSegmentedControl"] {
            background: var(--nav-dock);
            border: 1px solid var(--border-glass);
            border-radius: 18px;
            padding: 0.32rem;
            margin-bottom: 0.95rem;
        }

        div[data-testid="stSegmentedControl"] button {
            border-radius: 13px !important;
            font-weight: 600 !important;
            color: var(--text-sage) !important;
            transition: all 0.2s ease !important;
        }

        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[data-baseweb="tab"][aria-selected="true"] {
            background: var(--accent-white) !important;
            color: #133322 !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
        }

        /* Responsive 2-3 Column Metric Grid */
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 0.65rem;
            margin: 0.35rem 0 0.9rem 0;
        }

        .metric-tile {
            background: rgba(14, 39, 25, 0.62);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 16px;
            padding: 0.78rem 0.88rem;
            transition: all 0.2s ease;
        }

        .metric-tile:hover {
            border-color: var(--border-strong);
            transform: translateY(-1px);
        }

        .metric-label {
            font-size: 0.74rem;
            color: var(--text-sage);
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.22rem;
        }

        .metric-value {
            font-size: 1.24rem;
            font-weight: 800;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            word-break: break-word;
        }

        .metric-sub {
            font-size: 0.74rem;
            color: var(--accent-gold);
            margin-top: 0.2rem;
            font-weight: 600;
        }

        /* Status Pill Badge */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: var(--text-primary);
            font-weight: 700;
            font-size: 0.82rem;
            padding: 0.36rem 0.9rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--accent-gold);
            display: inline-block;
        }

        /* Class Chips */
        .chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin: 0.35rem 0 0.85rem 0;
        }

        .class-chip {
            background: rgba(14, 39, 25, 0.58);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: var(--text-primary);
            font-size: 0.77rem;
            font-weight: 600;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
        }

        /* Crisp White Primary CTA Download Buttons (like "Place to Order" in ref) */
        div[data-testid="stDownloadButton"] > button {
            width: 100%;
            min-height: 46px;
            border-radius: 999px !important;
            background: var(--accent-white) !important;
            color: #133322 !important;
            border: 1px solid var(--accent-white) !important;
            font-weight: 700 !important;
            box-shadow: 0 6px 16px rgba(6, 18, 11, 0.25);
            transition: all 0.2s ease !important;
        }

        div[data-testid="stDownloadButton"] > button:hover {
            background: #EAF2EC !important;
            border-color: #EAF2EC !important;
            transform: translateY(-1px);
        }

        div[data-testid="stDownloadButton"] > button:focus-visible {
            outline: 2px solid var(--accent-gold) !important;
            outline-offset: 2px;
        }

        /* File Uploader & Camera Input Harmonization */
        div[data-testid="stFileUploaderDropzone"] {
            background: rgba(14, 39, 25, 0.55) !important;
            border: 1px dashed rgba(255, 255, 255, 0.28) !important;
            border-radius: 16px !important;
        }

        div[data-testid="stCameraInput"] > div {
            border-radius: 16px !important;
            overflow: hidden;
            border: 1px solid var(--border-glass);
        }

        /* Rounded Media & Tables */
        div[data-testid="stImage"] img,
        div[data-testid="stVideo"] video {
            border-radius: 16px;
            border: 1px solid var(--border-glass);
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border-glass);
            border-radius: 14px;
            overflow: hidden;
        }

        div[data-testid="stExpander"] {
            background: rgba(14, 39, 25, 0.45);
            border: 1px solid var(--border-glass);
            border-radius: 14px;
        }

        /* Mobile Tuning */
        @media (max-width: 640px) {
            .main .block-container {
                padding-top: 0.65rem;
                padding-left: 0.65rem;
                padding-right: 0.65rem;
            }
            .botanical-hero {
                padding: 1.05rem 0.95rem 1.15rem 0.95rem;
                border-radius: 18px 18px 26px 26px;
            }
            .hero-title {
                font-size: 1.08rem;
            }
            [class*="st-key-card_"] {
                padding: 0.85rem 0.85rem !important;
                border-radius: 16px !important;
            }
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.5rem;
            }
            .metric-value {
                font-size: 1.06rem;
            }
            div[data-testid="stDataFrame"] {
                font-size: 0.82rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_class_name(raw_name: str) -> str:
    """Format snake_case class label into a clean readable label."""
    return str(raw_name).replace("_", " ").strip().title()


def render_hero() -> None:
    """Render curved Deep Botanical top banner."""
    st.markdown(
        f"""
        <div class="botanical-hero">
            <div class="hero-ornament-left">{SVG_LEAF_LINE_LEFT}</div>
            <div class="hero-ornament-right">{SVG_LEAF_LINE_RIGHT}</div>
            <div class="hero-inner">
                <div class="hero-badge-icon">{SVG_SCAN_ICON}</div>
                <div>
                    <p class="hero-eyebrow">YOLOv8n Plant Health Scanner</p>
                    <p class="hero-title">Deteksi Penyakit Daun Tomat</p>
                    <p class="hero-subtitle">Analisis cepat penyakit daun melalui gambar, kamera, dan video</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card_header(title: str, subtitle: str = "") -> None:
    """Render consistent section title inside a container card."""
    sub_html = f'<p class="card-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="card-head"><p class="card-title">{html.escape(title)}</p>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_metric_grid(items: list[dict]) -> None:
    """Render responsive 2-3 column metric tiles."""
    tiles_html = []
    for item in items:
        label = html.escape(str(item.get("label", "-")))
        value = html.escape(str(item.get("value", "-")))
        sub = item.get("sub")
        sub_html = f'<div class="metric-sub">{html.escape(str(sub))}</div>' if sub else ""
        tiles_html.append(
            f'<div class="metric-tile">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f"{sub_html}"
            f"</div>"
        )
    st.markdown(f'<div class="metric-grid">{"".join(tiles_html)}</div>', unsafe_allow_html=True)


def render_status_pill(text: str) -> None:
    """Render subtle dark-glass status pill with warm gold indicator."""
    st.markdown(
        f'<div class="status-pill"><span class="status-dot"></span><span>{html.escape(text)}</span></div>',
        unsafe_allow_html=True,
    )


def style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply transparent Deep Botanical styling to Altair charts."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#CFE1D4",
            titleColor="#F4F7F4",
            gridColor="rgba(255, 255, 255, 0.10)",
            domainColor="rgba(255, 255, 255, 0.18)",
            tickColor="rgba(255, 255, 255, 0.18)",
        )
        .configure_legend(
            labelColor="#DCE9DF",
            titleColor="#F4F7F4",
            orient="bottom",
        )
        .configure_title(
            color="#F4F7F4",
            fontSize=14,
            fontWeight="bold",
            anchor="start",
        )
    )


@st.cache_resource(show_spinner=False)
def _load_yolo_cached(path_str: str) -> YOLO:
    return YOLO(path_str)


def muat_model_aman(model_path: Path) -> tuple[YOLO | None, str | None]:
    """Load YOLO weights safely with clear error feedback."""
    if not model_path.exists():
        return None, f"File model `{model_path.name}` tidak ditemukan di folder aplikasi."
    if model_path.stat().st_size == 0:
        return None, f"File model `{model_path.name}` kosong (0 byte)."
    try:
        return _load_yolo_cached(str(model_path)), None
    except Exception as exc:
        return None, f"Gagal memuat model `{model_path.name}`: {exc}"


def baca_csv_aman(
    csv_path: Path, required_cols: list[str] | None = None
) -> tuple[pd.DataFrame | None, str | None]:
    """Read CSV safely, verifying existence, non-empty content, and required columns."""
    if not csv_path.exists():
        return None, f"File `{csv_path.name}` belum ditemukan."
    if csv_path.stat().st_size == 0:
        return None, f"File `{csv_path.name}` dalam keadaan kosong."
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return None, f"Gagal membaca `{csv_path.name}`: {exc}"

    if df.empty:
        return None, f"File `{csv_path.name}` tidak memiliki baris data."

    df.columns = [str(col).strip() for col in df.columns]
    if required_cols:
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            return None, f"Kolom wajib pada `{csv_path.name}` tidak lengkap: {', '.join(missing)}."
    return df, None


def baca_gambar_aman(img_path: Path) -> tuple[Image.Image | None, str | None]:
    """Open an image file safely."""
    if not img_path.exists():
        return None, f"Gambar `{img_path.name}` tidak ditemukan."
    if img_path.stat().st_size == 0:
        return None, f"Gambar `{img_path.name}` kosong."
    try:
        with Image.open(img_path) as img:
            return img.convert("RGB"), None
    except Exception as exc:
        return None, f"Gagal membuka gambar `{img_path.name}`: {exc}"


def build_summary_df(records: list[dict]) -> pd.DataFrame:
    """Aggregate detection records per class."""
    if not records:
        return pd.DataFrame(columns=["Kelas", "Label Asli", "Jumlah", "Rata-rata Confidence", "Confidence Tertinggi"])
    df = pd.DataFrame(records)
    grouped = (
        df.groupby("Label Asli", as_index=False)
        .agg(
            Jumlah=("Confidence", "count"),
            Rata=("Confidence", "mean"),
            Maks=("Confidence", "max"),
        )
        .sort_values(by=["Jumlah", "Maks"], ascending=[False, False])
    )
    grouped["Kelas"] = grouped["Label Asli"].apply(format_class_name)
    grouped["Rata-rata Confidence"] = grouped["Rata"].map(lambda v: f"{v:.1%}")
    grouped["Confidence Tertinggi"] = grouped["Maks"].map(lambda v: f"{v:.1%}")
    return grouped[["Kelas", "Label Asli", "Jumlah", "Rata-rata Confidence", "Confidence Tertinggi"]]


def encode_image_png(bgr_or_rgb_array: np.ndarray, is_bgr: bool = True) -> bytes:
    """Encode an image array into downloadable PNG bytes."""
    rgb = cv2.cvtColor(bgr_or_rgb_array, cv2.COLOR_BGR2RGB) if is_bgr else bgr_or_rgb_array
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def create_video_writer(out_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter trying H.264/avc1 first then mp4v fallback."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("Tidak dapat menginisialisasi encoder video MP4.")


def process_video_detection(
    model: YOLO, video_bytes: bytes, file_name: str, conf: float, iou: float
) -> tuple[bytes, list[dict], int, float]:
    """Run YOLO detection frame-by-frame on uploaded video bytes."""
    suffix = Path(file_name).suffix or ".mp4"
    in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    in_path, out_path = in_tmp.name, out_tmp.name
    in_tmp.close()
    out_tmp.close()

    records: list[dict] = []
    processed_frames = 0

    try:
        with open(in_path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise RuntimeError("Video tidak dapat dibuka. Pastikan format video valid.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Dimensi video tidak terbaca atau video kosong.")

        writer = create_video_writer(out_path, fps, width, height)
        progress = st.progress(0, text="Memproses frame video...")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                processed_frames += 1
                res = model.predict(frame, conf=conf, iou=iou, verbose=False)[0]
                annotated = res.plot()
                writer.write(annotated)

                for box in res.boxes:
                    cls_id = int(box.cls)
                    raw_label = str(model.names.get(cls_id, cls_id))
                    records.append(
                        {
                            "Frame": processed_frames,
                            "Waktu (detik)": round(processed_frames / fps, 2),
                            "Kelas": format_class_name(raw_label),
                            "Label Asli": raw_label,
                            "Confidence": float(box.conf),
                        }
                    )

                if total_frames > 0:
                    ratio = min(processed_frames / total_frames, 1.0)
                    progress.progress(ratio, text=f"Memproses frame {processed_frames}/{total_frames}...")
        finally:
            cap.release()
            writer.release()
            progress.empty()

        if processed_frames == 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("Tidak ada frame yang berhasil diproses dari video.")

        with open(out_path, "rb") as f:
            out_bytes = f.read()
        return out_bytes, records, processed_frames, fps
    finally:
        for tmp_p in (in_path, out_path):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass


def render_detection_results_card(
    records: list[dict],
    download_media_bytes: bytes,
    download_media_name: str,
    download_media_mime: str,
    media_button_label: str,
    extra_metrics: list[dict] | None = None,
) -> None:
    """Render summary metrics, tables, and download actions inside one unified card."""
    summary_df = build_summary_df(records)
    csv_bytes = summary_df.to_csv(index=False).encode("utf-8")

    with st.container(border=True, key="card_detect_summary"):
        render_card_header("Ringkasan & Unduh Hasil", "Rekap jumlah penyakit daun terdeteksi dan ekspor hasil.")
        if not records:
            st.warning("Tidak ada objek penyakit daun terdeteksi. Coba turunkan Confidence atau sesuaikan IoU threshold.")
        else:
            max_conf = max(r["Confidence"] for r in records)
            top_class = summary_df.iloc[0]["Kelas"]
            render_status_pill(f"Dominan: {top_class} • Keyakinan tertinggi {max_conf:.1%}")

            metrics = [
                {"label": "Total Deteksi", "value": len(records)},
                {"label": "Jenis Kelas", "value": len(summary_df)},
                {"label": "Confidence Tertinggi", "value": f"{max_conf:.1%}"},
            ]
            if extra_metrics:
                metrics.extend(extra_metrics)
            render_metric_grid(metrics)

            st.caption("Jumlah Objek per Kelas")
            st.dataframe(summary_df, width="stretch", hide_index=True)

            with st.expander("Lihat rincian setiap deteksi"):
                detail_df = pd.DataFrame(records)
                detail_df["Confidence"] = detail_df["Confidence"].map(lambda v: f"{v:.1%}")
                st.dataframe(detail_df, width="stretch", hide_index=True)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label=media_button_label,
                data=download_media_bytes,
                file_name=download_media_name,
                mime=download_media_mime,
            )
        with col_dl2:
            st.download_button(
                label="Unduh Ringkasan (.csv)",
                data=csv_bytes,
                file_name="ringkasan_deteksi.csv",
                mime="text/csv",
            )


def page_deteksi() -> None:
    """Render Page 1: Detection / Inference."""
    model, err = muat_model_aman(MODEL_PATH)
    if err:
        st.error(err)
        st.info("Pastikan file bobot `best.pt` berada di folder yang sama dengan `app.py`.")
        return

    with st.container(border=True, key="card_detect_ctrl"):
        render_card_header(
            "Input Media & Parameter Deteksi",
            "Pilih sumber gambar/video lalu atur Confidence dan IoU threshold secara real-time.",
        )
        sumber = st.segmented_control(
            "Sumber input",
            ["Upload Gambar", "Kamera", "Upload Video"],
            default="Upload Gambar",
            width="stretch",
            label_visibility="collapsed",
            key="input_source",
        ) or "Upload Gambar"

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        with col_s2:
            iou = st.slider("IoU threshold", 0.10, 0.95, 0.45, 0.05)

        if sumber == "Upload Gambar":
            media_file = st.file_uploader("Pilih gambar daun tomat", type=["jpg", "jpeg", "png"])
        elif sumber == "Kamera":
            media_file = st.camera_input("Ambil foto daun tomat")
        else:
            media_file = st.file_uploader("Pilih video daun tomat", type=["mp4", "mov", "avi", "mkv"])

    if media_file is None:
        st.info("Unggah gambar/video atau ambil foto lewat kamera untuk memulai deteksi.")
        return

    if sumber in ("Upload Gambar", "Kamera"):
        try:
            gambar = ImageOps.exif_transpose(Image.open(media_file)).convert("RGB")
        except Exception as exc:
            st.error(f"File gambar tidak valid atau rusak: {exc}")
            return

        hasil = model.predict(gambar, conf=conf, iou=iou, verbose=False)[0]
        annotated_bgr = hasil.plot()

        with st.container(border=True, key="card_detect_media"):
            render_card_header("Hasil Visual Deteksi", "Perbandingan foto sebelum dan sesudah deteksi (atas & bawah).")
            if sumber == "Upload Gambar":
                st.image(gambar, caption="Sebelum deteksi", width="stretch")
            st.image(annotated_bgr, channels="BGR", caption="Sesudah deteksi", width="stretch")

        records = []
        for idx, box in enumerate(hasil.boxes, start=1):
            cls_id = int(box.cls)
            raw_label = str(model.names.get(cls_id, cls_id))
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            records.append(
                {
                    "No": idx,
                    "Kelas": format_class_name(raw_label),
                    "Label Asli": raw_label,
                    "Confidence": float(box.conf),
                    "Koordinat Box": f"[{x1}, {y1}, {x2}, {y2}]",
                }
            )

        png_bytes = encode_image_png(annotated_bgr, is_bgr=True)
        render_detection_results_card(
            records=records,
            download_media_bytes=png_bytes,
            download_media_name="hasil_deteksi.png",
            download_media_mime="image/png",
            media_button_label="Unduh Gambar Hasil (.png)",
        )
        return

    # Video inference mode
    video_bytes = media_file.getvalue()
    if not video_bytes:
        st.error("File video yang diunggah kosong.")
        return

    cache_key = (media_file.name, len(video_bytes), conf, iou)
    if st.session_state.get("video_cache_key") != cache_key:
        try:
            out_bytes, records, total_frames, fps = process_video_detection(
                model, video_bytes, media_file.name, conf, iou
            )
            st.session_state["video_cache_key"] = cache_key
            st.session_state["video_cache_val"] = (out_bytes, records, total_frames, fps)
        except Exception as exc:
            st.error(f"Gagal memproses video: {exc}")
            return
    else:
        out_bytes, records, total_frames, fps = st.session_state["video_cache_val"]

    with st.container(border=True, key="card_detect_media"):
        render_card_header("Video Hasil Deteksi", "Bounding box, label kelas, dan confidence terpasang di setiap frame.")
        st.video(out_bytes)

    render_detection_results_card(
        records=records,
        download_media_bytes=out_bytes,
        download_media_name=f"hasil_{Path(media_file.name).stem}.mp4",
        download_media_mime="video/mp4",
        media_button_label="Unduh Video Hasil (.mp4)",
        extra_metrics=[
            {"label": "Frame Diproses", "value": total_frames},
            {"label": "FPS Video", "value": f"{fps:.1f}"},
        ],
    )


def page_dataset() -> None:
    """Render Page 2: Dataset Summary Dashboard."""
    with st.container(border=True, key="card_ds_split"):
        render_card_header("Komposisi Pembagian Dataset", "Ringkasan pembagian data train, valid, dan test dari dataset_split.csv.")
        df_split, err_split = baca_csv_aman(DATASET_SPLIT_PATH, required_cols=["split", "gambar"])
        if err_split:
            st.warning(f"Data split tidak tersedia: {err_split}")
        else:
            total_img = int(pd.to_numeric(df_split["gambar"], errors="coerce").fillna(0).sum())
            total_unlabeled = (
                int(pd.to_numeric(df_split["tanpa_label"], errors="coerce").fillna(0).sum())
                if "tanpa_label" in df_split.columns
                else 0
            )

            metric_items = [{"label": "Total Gambar", "value": f"{total_img:,}"}]
            for _, row in df_split.iterrows():
                split_name = str(row["split"]).upper()
                count_val = int(pd.to_numeric(row["gambar"], errors="coerce") or 0)
                pct_text = f"{row['persen']}%" if "persen" in df_split.columns and pd.notna(row["persen"]) else None
                metric_items.append({"label": f"Split {split_name}", "value": f"{count_val:,}", "sub": pct_text})
            metric_items.append({"label": "Tanpa Label", "value": f"{total_unlabeled:,}"})
            render_metric_grid(metric_items)

            col_a, col_b = st.columns([1.2, 1])
            with col_a:
                chart_split = style_chart(
                    alt.Chart(df_split)
                    .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
                    .encode(
                        x=alt.X("split:N", title="Split Data", sort=None),
                        y=alt.Y("gambar:Q", title="Jumlah Gambar"),
                        color=alt.Color(
                            "split:N",
                            scale=alt.Scale(range=["#FFFFFF", "#7FD1A1", "#E6BE4B"]),
                            legend=None,
                        ),
                        tooltip=["split", "gambar", "persen"] if "persen" in df_split.columns else ["split", "gambar"],
                    )
                    .properties(height=240, title="Proporsi Split Dataset")
                )
                st.altair_chart(chart_split, width="stretch")
            with col_b:
                st.caption("Tabel Komposisi Split")
                st.dataframe(df_split, width="stretch", hide_index=True)

    with st.container(border=True, key="card_ds_classes"):
        df_kelas, err_kelas = baca_csv_aman(DATASET_KELAS_PATH, required_cols=["kelas"])
        if err_kelas:
            render_card_header("Daftar Kelas & Distribusi", "Distribusi sampel per kelas dari dataset_kelas.csv.")
            st.warning(f"Data kelas tidak tersedia: {err_kelas}")
            return

        df_classes_only = df_kelas[df_kelas["kelas"].astype(str).str.lower() != "total"].copy()
        if df_classes_only.empty:
            render_card_header("Daftar Kelas & Distribusi")
            st.warning("Tidak ada daftar kelas valid di `dataset_kelas.csv`.")
            return

        render_card_header(
            f"Daftar Kelas Objek ({len(df_classes_only)} Kelas)",
            "Label penyakit & kondisi daun tomat beserta distribusi sampelnya.",
        )
        chips_html = "".join(
            f'<span class="class-chip">{html.escape(format_class_name(c))} ({html.escape(str(c))})</span>'
            for c in df_classes_only["kelas"]
        )
        st.markdown(f'<div class="chip-wrap">{chips_html}</div>', unsafe_allow_html=True)

        split_cols = [c for c in ["train", "valid", "test"] if c in df_classes_only.columns]
        if split_cols:
            melted = df_classes_only.melt(
                id_vars=["kelas"], value_vars=split_cols, var_name="Split", value_name="Jumlah"
            )
            chart_kelas = style_chart(
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("kelas:N", title="Kelas", sort="-x"),
                    x=alt.X("Jumlah:Q", title="Jumlah Sampel"),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(domain=split_cols, range=["#7FD1A1", "#FFFFFF", "#E6BE4B"][: len(split_cols)]),
                    ),
                    tooltip=["kelas", "Split", "Jumlah"],
                )
                .properties(height=340, title="Distribusi Sampel per Kelas")
            )
            st.altair_chart(chart_kelas, width="stretch")

        st.caption("Tabel Distribusi per Kelas")
        st.dataframe(df_kelas, width="stretch", hide_index=True)


def page_evaluasi() -> None:
    """Render Page 3: Model Evaluation & Performance."""
    with st.container(border=True, key="card_eval_trends"):
        render_card_header(
            "Tren Pelatihan per Epoch",
            "Metrik performa dan nilai loss sepanjang proses pelatihan dari results.csv & results.png.",
        )
        df_res, err_res = baca_csv_aman(RESULTS_CSV_PATH, required_cols=["epoch"])
        if err_res:
            st.warning(f"Data `results.csv` tidak tersedia: {err_res}")
        else:
            last_row = df_res.iloc[-1]
            best_map50 = df_res["metrics/mAP50(B)"].max() if "metrics/mAP50(B)" in df_res.columns else None
            metric_cards = [{"label": "Total Epoch", "value": int(last_row["epoch"])}]
            for col_name, label in [
                ("metrics/precision(B)", "Precision Akhir"),
                ("metrics/recall(B)", "Recall Akhir"),
                ("metrics/mAP50(B)", "mAP@50 Akhir"),
                ("metrics/mAP50-95(B)", "mAP@50-95 Akhir"),
            ]:
                if col_name in df_res.columns:
                    val = float(last_row[col_name])
                    sub = (
                        f"Tertinggi: {best_map50:.1%}"
                        if col_name == "metrics/mAP50(B)" and best_map50 is not None
                        else None
                    )
                    metric_cards.append({"label": label, "value": f"{val:.1%}", "sub": sub})
            render_metric_grid(metric_cards)

            view_mode = st.segmented_control(
                "Pilih tren metrik",
                ["Metrik Deteksi", "Training & Val Loss"],
                default="Metrik Deteksi",
                width="stretch",
                label_visibility="collapsed",
                key="eval_trend_mode",
            ) or "Metrik Deteksi"

            if view_mode == "Metrik Deteksi":
                cols = [
                    c
                    for c in [
                        "metrics/precision(B)",
                        "metrics/recall(B)",
                        "metrics/mAP50(B)",
                        "metrics/mAP50-95(B)",
                    ]
                    if c in df_res.columns
                ]
                if cols:
                    melted = df_res.melt(id_vars=["epoch"], value_vars=cols, var_name="Metrik", value_name="Nilai")
                    chart = style_chart(
                        alt.Chart(melted)
                        .mark_line(strokeWidth=2.5)
                        .encode(
                            x=alt.X("epoch:Q", title="Epoch"),
                            y=alt.Y("Nilai:Q", title="Skor (0-1)", scale=alt.Scale(domain=[0, 1.05])),
                            color=alt.Color(
                                "Metrik:N",
                                title="Metrik",
                                scale=alt.Scale(range=["#FFFFFF", "#7FD1A1", "#E6BE4B", "#A8E0BE"]),
                            ),
                            tooltip=["epoch", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")],
                        )
                        .properties(height=290)
                    )
                    st.altair_chart(chart, width="stretch")
                else:
                    st.info("Kolom metrik deteksi tidak ditemukan di `results.csv`.")
            else:
                loss_cols = [
                    c
                    for c in [
                        "train/box_loss",
                        "val/box_loss",
                        "train/cls_loss",
                        "val/cls_loss",
                        "train/dfl_loss",
                        "val/dfl_loss",
                    ]
                    if c in df_res.columns
                ]
                if loss_cols:
                    melted_loss = df_res.melt(
                        id_vars=["epoch"], value_vars=loss_cols, var_name="Loss", value_name="Nilai"
                    )
                    chart_loss = style_chart(
                        alt.Chart(melted_loss)
                        .mark_line(strokeWidth=2.2)
                        .encode(
                            x=alt.X("epoch:Q", title="Epoch"),
                            y=alt.Y("Nilai:Q", title="Nilai Loss"),
                            color=alt.Color(
                                "Loss:N",
                                title="Komponen Loss",
                                scale=alt.Scale(range=["#FFFFFF", "#E6BE4B", "#7FD1A1", "#F28B82", "#A8E0BE", "#8AB4F8"]),
                            ),
                            tooltip=["epoch", "Loss", alt.Tooltip("Nilai:Q", format=".4f")],
                        )
                        .properties(height=290)
                    )
                    st.altair_chart(chart_loss, width="stretch")
                else:
                    st.info("Kolom loss tidak ditemukan di `results.csv`.")

            with st.expander("Lihat tabel lengkap results.csv"):
                st.dataframe(df_res, width="stretch", hide_index=True)

        res_img, err_res_img = baca_gambar_aman(RESULTS_PNG_PATH)
        if err_res_img:
            st.info(err_res_img)
        else:
            st.image(res_img, caption="Ringkasan Kurva Pelatihan & Validasi (results.png)", width="stretch")

    with st.container(border=True, key="card_eval_perclass"):
        render_card_header(
            "Evaluasi Performa per Kelas",
            "Perbandingan precision, recall, mAP50, dan mAP50-95 dari evaluasi_per_kelas.csv.",
        )
        df_eval, err_eval = baca_csv_aman(EVAL_KELAS_PATH, required_cols=["kelas"])
        if err_eval:
            st.warning(f"Data `evaluasi_per_kelas.csv` tidak tersedia: {err_eval}")
        else:
            metric_cols = [c for c in ["precision", "recall", "mAP50", "mAP50-95"] if c in df_eval.columns]
            if metric_cols:
                selected_metric = st.selectbox(
                    "Pilih metrik perbandingan antar kelas", metric_cols, index=min(2, len(metric_cols) - 1)
                )
                chart_cls = style_chart(
                    alt.Chart(df_eval)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        y=alt.Y("kelas:N", title="Kelas", sort="-x"),
                        x=alt.X(f"{selected_metric}:Q", title=selected_metric, scale=alt.Scale(domain=[0, 1.05])),
                        color=alt.value("#95D5B2"),
                        tooltip=["kelas"] + metric_cols,
                    )
                    .properties(height=320, title=f"Perbandingan {selected_metric} Tiap Kelas")
                )
                st.altair_chart(chart_cls, width="stretch")

            formatted_eval = df_eval.copy()
            for col in metric_cols:
                formatted_eval[col] = formatted_eval[col].map(lambda v: f"{float(v):.1%}")
            st.dataframe(formatted_eval, width="stretch", hide_index=True)

    with st.container(border=True, key="card_eval_gallery"):
        render_card_header(
            "Galeri Grafik Evaluasi Model",
            "Confusion matrix dan kurva evaluasi performa bounding box beserta keterangannya.",
        )
        for idx in range(0, len(GALLERY_ITEMS), 2):
            cols = st.columns(2)
            for offset, (col, (filename, title, desc)) in enumerate(zip(cols, GALLERY_ITEMS[idx : idx + 2])):
                with col:
                    with st.container(border=True, key=f"card_gal_{idx + offset}"):
                        st.markdown(f"**{title}**")
                        img, img_err = baca_gambar_aman(BASE_DIR / filename)
                        if img_err:
                            st.warning(img_err)
                        else:
                            st.image(img, caption=filename, width="stretch")
                        st.caption(desc)


def main() -> None:
    inject_styles()
    render_hero()

    halaman = st.segmented_control(
        "Navigasi halaman",
        ["Deteksi", "Dataset", "Evaluasi"],
        default="Deteksi",
        width="stretch",
        label_visibility="collapsed",
        key="main_nav",
    ) or "Deteksi"

    if halaman == "Deteksi":
        page_deteksi()
    elif halaman == "Dataset":
        page_dataset()
    else:
        page_evaluasi()


if __name__ == "__main__":
    main()
