# ============================================================
# PCB VISION - AI PCB INSPECTION SYSTEM
# PART 1/5: SETUP, DATABASE, MODEL AND DESIGN
# ============================================================

import sqlite3
import base64
import html
from pathlib import Path
from datetime import datetime
from io import BytesIO

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PCB Vision | AI Inspection",
    page_icon=":material/developer_board:",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "pcb_cnn_restored.keras"
DB_PATH = BASE_DIR / "pcb_history.db"

VISUAL_DIR = BASE_DIR / "Visual"

BANNER_PATH = VISUAL_DIR / "pcb_banner.jpeg"
LOGO_PATH = VISUAL_DIR / "pcb_logo.jpeg"

DECISION_THRESHOLD = 0.5
MAX_UPLOAD_MB = 5


# ============================================================
# 3. DATABASE
# ============================================================

def get_connection():
    connection = sqlite3.connect(
        DB_PATH,
        timeout=20
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS inspections (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                score REAL NOT NULL,

                predicted_class TEXT NOT NULL,

                is_good INTEGER NOT NULL,

                timestamp TEXT NOT NULL,

                image_thumbnail BLOB

            )
        """)

        connection.commit()


def save_inspection(result, image):

    thumbnail_data = None

    try:

        thumbnail = image.copy()

        thumbnail.thumbnail((500, 500))

        buffer = BytesIO()

        thumbnail.save(
            buffer,
            format="JPEG",
            quality=85
        )

        thumbnail_data = buffer.getvalue()

    except Exception:
        pass

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO inspections
            (
                filename,
                score,
                predicted_class,
                is_good,
                timestamp,
                image_thumbnail
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            result["filename"],
            float(result["score"]),
            result["class"],
            int(result["is_good"]),
            result["timestamp"],
            thumbnail_data
        ))

        connection.commit()

        return cursor.lastrowid


def get_all_inspections():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM inspections
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_latest_inspection():

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM inspections
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()

    return dict(row) if row else None


def delete_inspection(record_id):

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM inspections WHERE id = ?",
            (int(record_id),)
        )

        connection.commit()


def delete_all_inspections():

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM inspections"
        )

        connection.commit()


initialize_database()


# ============================================================
# 4. SESSION STATE
# ============================================================

if "page_navigation" not in st.session_state:
    st.session_state.page_navigation = "Dashboard"

if "confirm_delete_id" not in st.session_state:
    st.session_state.confirm_delete_id = None

if "confirm_clear_history" not in st.session_state:
    st.session_state.confirm_clear_history = False

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ============================================================
# 5. HTML RENDERING
# ============================================================

def render_html(content):
    st.html(content)


# ============================================================
# PROFESSIONAL SVG ICONS
# ============================================================

STAT_ICONS = {
    "total": """
    <svg viewBox="0 0 24 24">
        <rect x="5" y="3" width="14" height="18"
              rx="2" fill="none" stroke="currentColor"
              stroke-width="1.8"/>
        <path d="M9 3V2h6v1M8 8h8M8 12h8M8 16h5"
              fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linecap="round"/>
    </svg>
    """,

    "good": """
    <svg viewBox="0 0 24 24">
        <circle cx="12" cy="12" r="9"
                fill="none" stroke="currentColor"
                stroke-width="1.8"/>
        <path d="m8 12 2.5 2.5L16 9"
              fill="none" stroke="currentColor"
              stroke-width="2" stroke-linecap="round"
              stroke-linejoin="round"/>
    </svg>
    """,

    "defective": """
    <svg viewBox="0 0 24 24">
        <path d="M10.3 3.8 2.7 17a2 2 0 0 0 1.7 3h15.2a2 2 0 0 0 1.7-3L13.7 3.8a2 2 0 0 0-3.4 0Z"
              fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M12 9v4m0 3h.01"
              fill="none" stroke="currentColor"
              stroke-width="2" stroke-linecap="round"/>
    </svg>
    """,

    "model": """
    <svg viewBox="0 0 24 24">
        <path d="m12 3 9 5-9 5-9-5 9-5Z"
              fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linejoin="round"/>
        <path d="m3 12 9 5 9-5M3 16l9 5 9-5"
              fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linejoin="round"/>
    </svg>
    """
}


# ============================================================
# 6. CSS DESIGN
# ============================================================

render_html("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

:root {
    --bg: #071321;
    --panel: #10243a;
    --border: #24435c;
    --text: #edf5fb;
    --muted: #9bb0c3;
    --teal: #12c8c4;
    --cyan: #35d8ed;
    --green: #24c98a;
    --red: #f06478;
}


/* MAIN BACKGROUND */

.stApp {
    background: #071321;
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(7,19,33,.92);
}

.block-container {
    max-width: 1600px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4, p, label {
    color: var(--text);
}

[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}


/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0c2032,
        #091827
    );

    border-right: 1px solid #1c3c53;
}

.brand {
    padding: 12px 3px 19px;
}

.brand-title {
    color: #f4fbff;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .5px;
}

.brand-title span {
    color: var(--teal);
}

.brand-subtitle {
    color: #9bb0c3;
    font-size: 10px;
    letter-spacing: 1px;
    margin-top: 5px;
}

.brand-mark {
    color: var(--teal);
    font-size: 25px;
    margin-right: 8px;
}

.brand-logo {
    width: 39px;
    height: 39px;
    object-fit: contain;
    margin-right: 9px;
}

.sidebar-status {
    border: 1px solid rgba(36,201,138,.4);
    background: rgba(36,201,138,.08);
    border-radius: 11px;
    padding: 13px;
    color: #d9e8f1;
    font-size: 12px;
    margin-top: 15px;
}

.sidebar-status strong {
    display: block;
    color: var(--green);
    margin-top: 6px;
    font-size: 13px;
}

.sidebar-small {
    color: var(--muted);
    font-size: 10px;
    line-height: 1.8;
}


/* SIDEBAR NAVIGATION */

[data-testid="stSidebar"] .stButton > button {
    text-align: left;
    justify-content: flex-start;
    min-height: 42px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    background: transparent;
    border: 1px solid transparent;
    color: #d9e7f1 !important;
    box-shadow: none;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(
        100deg,
        #087f91,
        #10aeb5
    );

    border-color: #17c9ce;
    color: white !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #15364d;
    border-color: #28647a;
}


/* PAGE HEADING */

.page-heading {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 3px 0 4px;
}

.page-heading .heading-icon {
    color: var(--teal);
    font-size: 24px;
}

.page-heading h1 {
    font-size: 26px;
    font-weight: 800;
    margin: 0;
    color: #f2f8fc;
}

.page-subtitle {
    color: var(--muted);
    font-size: 11px;
    margin: 0 0 17px 36px;
}


/* TOP BAR */

.topbar {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 20px;
    color: #c1d3e0;
    font-size: 11px;
    margin-bottom: 12px;
}


/* HERO BANNER */

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid #16849a;
    border-radius: 13px;
    min-height: 142px;
    padding: 20px 25px;
    margin: 5px 0 15px;

    background:
        linear-gradient(
            90deg,
            rgba(5,22,37,.98) 0%,
            rgba(5,28,43,.90) 48%,
            rgba(5,28,43,.15) 100%
        ),
        var(--banner-image) right center / cover no-repeat;
}

.hero-kicker {
    color: var(--teal);
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h2 {
    color: #f5fbff;
    font-size: 28px;
    font-weight: 800;
    margin: 7px 0;
    line-height: 1.2;
}

.hero h2 span {
    color: var(--cyan);
}

.hero p {
    color: #c0d0dc;
    font-size: 11px;
    line-height: 1.6;
    max-width: 570px;
    margin: 0;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(53,216,237,.4);
    background: rgba(53,216,237,.09);
    color: #a9f4fa;
    border-radius: 20px;
    padding: 5px 10px;
    margin-top: 10px;
    font-size: 9px;
    font-weight: 700;
}


/* SECTION HEADINGS */

.section-title {
    color: #f1f7fb;
    font-size: 17px;
    font-weight: 750;
    margin: 5px 0 3px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 10px;
    margin-bottom: 12px;
}


/* STATISTIC CARDS */

.stat-card {
    min-height: 105px;
    border-radius: 11px;
    padding: 13px;
    background: linear-gradient(
        145deg,
        #142b43,
        #0e2034
    );
    border: 1px solid #27465f;
}

.stat-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-label {
    color: #c1d1dd;
    font-size: 10px;
    font-weight: 700;
}

.stat-icon {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    background: rgba(53,216,237,.12);
    color: #55c9ff;
}

.stat-icon svg {
    width: 23px;
    height: 23px;
}

.stat-good .stat-icon {
    color: #36d9a0;
    background: rgba(36,201,138,.13);
}

.stat-bad .stat-icon {
    color: #ff788d;
    background: rgba(240,100,120,.13);
}

.stat-model .stat-icon {
    color: #b5a1ff;
    background: rgba(145,120,255,.14);
}

.stat-value {
    font-size: 25px;
    font-weight: 800;
    color: #f7fbff;
    margin-top: 8px;
    line-height: 1.1;
}

.stat-note {
    color: #91a9bc;
    font-size: 9px;
    margin-top: 4px;
}

.stat-good {
    border-color: rgba(36,201,138,.42);
}

.stat-good .stat-icon {
    color: var(--green);
    background: rgba(36,201,138,.12);
}

.stat-bad {
    border-color: rgba(240,100,120,.42);
}

.stat-bad .stat-icon {
    color: var(--red);
    background: rgba(240,100,120,.12);
}

.stat-model .stat-value {
    color: var(--green);
    font-size: 19px;
}


/* PANELS */

.panel {
    background: linear-gradient(
        145deg,
        #10263c,
        #0c1e31
    );
    border: 1px solid #24465f;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 10px;
}

.panel-heading {
    display: flex;
    align-items: center;
    gap: 9px;
    color: #f0f7fb;
    font-size: 15px;
    font-weight: 750;
}

.panel-heading i {
    color: var(--teal);
    font-size: 17px;
}

.panel-description {
    color: var(--muted);
    font-size: 10px;
    margin: 4px 0 12px 26px;
}


/* CLASSIFICATION LABELS */

.result-good,
.result-bad {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 750;
}

.result-good {
    color: #62e4ad;
    background: rgba(36,201,138,.10);
    border: 1px solid rgba(36,201,138,.55);
}

.result-bad {
    color: #ff8797;
    background: rgba(240,100,120,.10);
    border: 1px solid rgba(240,100,120,.55);
}

.info-label {
    color: #8fa8bc;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.info-value {
    color: #eaf4fa;
    font-size: 11px;
    font-weight: 600;
    overflow-wrap: anywhere;
    margin-top: 4px;
}

.model-note {
    border: 1px solid #2a4b63;
    background: #10283e;
    color: #b7c9d7;
    border-radius: 9px;
    padding: 10px;
    font-size: 10px;
    line-height: 1.6;
}

.muted {
    color: var(--muted);
    font-size: 11px;
}


/* FILE UPLOADER */

div[data-testid="stFileUploader"] {
    border: 1px dashed #3a7188;
    border-radius: 10px;
    padding: 8px;
    background: rgba(9,31,48,.55);
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] small {
    color: #c3d5e2 !important;
}


/* BUTTONS */

.stButton > button {
    border-radius: 8px;
    min-height: 37px;
    font-weight: 700;
    border: 1px solid #1aaeb8;
    background: linear-gradient(
        100deg,
        #087f91,
        #10b9bb
    );
    color: #f4ffff !important;
}

.stButton > button[kind="secondary"] {
    background: #142c42;
    color: #d8e7f1 !important;
    border: 1px solid #34536a;
}


/* METRICS AND TABLES */

[data-testid="stMetric"] {
    background: #10263c;
    border: 1px solid #294961;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stMetricLabel"] {
    color: #9fb5c6 !important;
}

[data-testid="stMetricValue"] {
    color: #f3f9fc !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #294961;
    border-radius: 9px;
}

.stAlert {
    border-radius: 9px;
}

hr {
    border-color: #244158;
}

.footer {
    text-align: center;
    color: #71899c;
    font-size: 9px;
    padding: 20px 0 5px;
}

</style>
""")


# ============================================================
# 7. BANNER IMAGE
# ============================================================

banner_css = "none"

if BANNER_PATH.exists():

    image_bytes = BANNER_PATH.read_bytes()

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    banner_css = (
        "url('data:image/jpeg;base64,"
        + encoded_image
        + "')"
    )

render_html(f"""
<style>
.hero {{
    --banner-image: {banner_css};
}}
</style>
""")


# ============================================================
# 8. LOAD CNN MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading CNN model...")
def load_cnn_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


try:

    model = load_cnn_model()

    model_connected = True

    model_error = None

except Exception as error:

    model = None

    model_connected = False

    model_error = str(error)

# ============================================================
# PCB VISION
# PART 2/5: NAVIGATION, DASHBOARD AND IMAGE INSPECTION
# ============================================================


# ============================================================
# 9. FONT AWESOME ICONS
# ============================================================

render_html("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">
""")


# ============================================================
# 10. HELPER FUNCTIONS
# ============================================================

def page_heading(icon_class, title, description):

    render_html(f"""
        <div class="page-heading">
            <i class="{icon_class} heading-icon"></i>
            <h1>{html.escape(title)}</h1>
        </div>

        <div class="page-subtitle">
            {html.escape(description)}
        </div>
    """)


def section_heading(title, description=None):

    render_html(f"""
        <div class="section-title">
            {html.escape(title)}
        </div>
    """)

    if description:

        render_html(f"""
            <div class="section-subtitle">
                {html.escape(description)}
            </div>
        """)


def render_result_badge(is_good):

    if is_good:

        render_html("""
            <div class="result-good">
                <i class="fa-solid fa-circle-check"></i>
                GOOD PCB
            </div>
        """)

    else:

        render_html("""
            <div class="result-bad">
                <i class="fa-solid fa-triangle-exclamation"></i>
                DEFECTIVE PCB
            </div>
        """)


def classify_image(image, filename):

    if not model_connected or model is None:

        raise RuntimeError(
            "CNN model is unavailable."
        )

    # Assumes model already includes Rescaling(1./255).
    resized_image = image.resize((224, 224))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    prediction = model.predict(
        image_array,
        verbose=0
    )

    score = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    # Assumed original class mapping:
    # 0 = Defective, 1 = Good
    is_good = score >= DECISION_THRESHOLD

    predicted_class = (
        "Good PCB"
        if is_good
        else "Defective PCB"
    )

    return {
        "filename": filename,
        "score": score,
        "class": predicted_class,
        "is_good": is_good,
        "timestamp": datetime.now().strftime(
            "%d %b %Y, %H:%M:%S"
        )
    }


def show_history_table(history):

    if not history:

        st.info(
            "No inspection records available."
        )

        return

    table_data = []

    for index, item in enumerate(history, start=1):

        score = float(item["score"])

        table_data.append({
            "No.": index,
            "File Name": item["filename"],
            "Prediction Result": item["predicted_class"],
            "Model Output": f"{score * 100:.2f}%",
            "Date & Time": item["timestamp"]
        })

    st.dataframe(
        pd.DataFrame(table_data),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    # LOGO IMAGE

    if LOGO_PATH.exists():

        logo_bytes = LOGO_PATH.read_bytes()

        logo_base64 = base64.b64encode(
            logo_bytes
        ).decode("utf-8")

        logo_html = f"""
            <img
                src="data:image/jpeg;base64,{logo_base64}"
                class="brand-logo"
            >
        """

    else:

        logo_html = """
            <i class="fa-solid fa-microchip brand-mark"></i>
        """

    render_html(f"""
        <div class="brand">

            <div style="
                display:flex;
                align-items:center;
            ">

                {logo_html}

                <div class="brand-title">
                    PCB <span>VISION</span>
                </div>

            </div>

            <div class="brand-subtitle">
                AI PCB INSPECTION SYSTEM
            </div>

        </div>
    """)

    st.divider()

    navigation = [
        ("Dashboard", ":material/dashboard:"),
        ("Image Inspection", ":material/image:"),
        ("Classification Results", ":material/analytics:"),
        ("Inspection History", ":material/history:"),
        ("About", ":material/info:"),
        ("Settings", ":material/settings:")
    ]

    for name, icon in navigation:

        active = (
            st.session_state.page_navigation == name
        )

        if st.button(
            name,
            key=f"navigation_{name}",
            icon=icon,
            type="primary" if active else "secondary",
            use_container_width=True
        ):

            st.session_state.page_navigation = name

            st.rerun()

    page = st.session_state.page_navigation

    st.divider()

    if model_connected:

        render_html("""
            <div class="sidebar-status">

                <div>
                    <i class="fa-solid fa-microchip"></i>
                    &nbsp; Model Status
                </div>

                <strong>
                    <i class="fa-solid fa-circle"></i>
                    &nbsp; ONLINE
                </strong>

            </div>
        """)

    else:

        st.error("CNN model unavailable")

    render_html("""
        <div class="sidebar-small">
            <br>
            <b>CNN Architecture</b><br>
            PCB Defect Classification<br>
            Input: 224 × 224 RGB<br>
            Classes: Good / Defective
        </div>
    """)


# ============================================================
# 12. HEADER WITH DATE AND TIME
# ============================================================

now = datetime.now()

render_html(f"""
    <div class="topbar">

        <span>
            <i class="fa-regular fa-calendar"></i>
            &nbsp; {now.strftime("%a, %d %b %Y")}
        </span>

        <span>
            <i class="fa-regular fa-clock"></i>
            &nbsp; {now.strftime("%H:%M")}
        </span>

        <span>
            <i class="fa-regular fa-circle-user"
               style="font-size:20px"></i>
        </span>

    </div>
""")


# ============================================================
# 13. HERO BANNER
# ============================================================

render_html("""
    <div class="hero">

        <div class="hero-kicker">
            AI-POWERED INSPECTION
        </div>

        <h2>
            PCB Defect <span>Classification</span>
        </h2>

        <p>
            Automatically analyse PCB images using a
            Convolutional Neural Network (CNN) to classify
            boards as Good or Defective with consistency.
        </p>

        <div class="hero-tag">
            <i class="fa-solid fa-microchip"></i>
            CNN INSPECTION SYSTEM
        </div>

    </div>
""")


# ============================================================
# 14. DASHBOARD
# ============================================================

if page == "Dashboard":

    page_heading(
        "fa-solid fa-chart-column",
        "Dashboard",
        "Overview of PCB inspection activities and model performance."
    )

    history = get_all_inspections()

    total_count = len(history)

    good_count = sum(
        int(item["is_good"])
        for item in history
    )

    defective_count = total_count - good_count

    # --------------------------------------------------------
    # STATISTIC CARDS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(
        4,
        gap="small"
    )

    cards = [
        (
            c1,
            "Total Inspections",
            total_count,
            "Images analysed",
            "total",
            ""
        ),
        (
            c2,
            "Good PCB",
            good_count,
            "Predicted as good",
            "good",
            "stat-good"
        ),
        (
            c3,
            "Defective PCB",
            defective_count,
            "Predicted as defective",
            "defective",
            "stat-bad"
        ),
        (
            c4,
            "Model Status",
            "ONLINE" if model_connected else "OFFLINE",
            "CNN model availability",
            "model",
            "stat-model"
        )
    ]

    # SVG icons are displayed inside the original small icon boxes.
    for column, label, value, note, icon_key, extra_class in cards:

        with column:

            icon_colors = {
                "total": "#55c9ff",
                "good": "#36d9a0",
                "defective": "#ff788d",
                "model": "#b5a1ff"
            }
            icon_svg = STAT_ICONS[icon_key].replace(
                "currentColor", icon_colors[icon_key]
            ).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" width="23" height="23" ')
            icon_base64 = base64.b64encode(icon_svg.encode("utf-8")).decode("ascii")

            render_html(f"""
                <div class="stat-card {extra_class}">

                    <div class="stat-top">

                        <div class="stat-label">
                            {label}
                        </div>

                        <div class="stat-icon">
                            <img src="data:image/svg+xml;base64,{icon_base64}" width="23" height="23" alt="">
                        </div>

                    </div>

                    <div class="stat-value">
                        {value}
                    </div>

                    <div class="stat-note">
                        {note}
                    </div>

                </div>
            """)

    if model_error:

        st.error(
            f"Model loading error: {model_error}"
        )

    st.write("")

    # --------------------------------------------------------
    # INSPECTION WORKSPACE
    # --------------------------------------------------------

    left, right = st.columns(
        [1, 1.2],
        gap="small"
    )

    with left:

        render_html("""
            <div class="panel">

                <div class="panel-heading">
                    <i class="fa-solid fa-cloud-arrow-up"></i>
                    Inspection Workspace
                </div>

                <div class="panel-description">
                    Upload a PCB image to perform defect classification.
                </div>

            </div>
        """)

        if st.button(
            "Open Image Inspection",
            use_container_width=True
        ):

            st.session_state.page_navigation = "Image Inspection"

            st.rerun()

        render_html("""
            <div class="model-note">

                <b>Supported formats:</b> JPG, JPEG, PNG<br>

                <b>Maximum file size:</b> 5 MB<br>

                <b>Model input:</b> 224 × 224 RGB

            </div>
        """)

    # --------------------------------------------------------
    # LATEST PREDICTION
    # --------------------------------------------------------

    with right:

        latest = get_latest_inspection()

        render_html("""
            <div class="panel">

                <div class="panel-heading">
                    <i class="fa-solid fa-crosshairs"></i>
                    Latest Prediction
                </div>

                <div class="panel-description">
                    The most recent classification result.
                </div>

            </div>
        """)

        if latest:

            image_col, details_col = st.columns(
                [0.85, 1.15],
                gap="small"
            )

            with image_col:

                if latest["image_thumbnail"]:

                    st.image(
                        latest["image_thumbnail"],
                        use_container_width=True
                    )

                else:

                    st.caption(
                        "Image preview unavailable."
                    )

            with details_col:

                render_html("""
                    <div class="info-label">
                        PREDICTED CLASS
                    </div>
                """)

                render_result_badge(
                    bool(latest["is_good"])
                )

                st.write("")

                render_html(f"""
                    <div class="info-label">
                        FILE NAME
                    </div>

                    <div class="info-value">
                        {html.escape(latest["filename"])}
                    </div>

                    <br>

                    <div class="info-label">
                        MODEL OUTPUT
                    </div>

                    <div class="info-value">
                        {float(latest["score"]) * 100:.2f}%
                    </div>
                """)

                st.caption(
                    latest["timestamp"]
                )

        else:

            st.info(
                "No predictions yet. Upload a PCB image to begin."
            )

    # --------------------------------------------------------
    # RECENT INSPECTION HISTORY
    # --------------------------------------------------------

    st.write("")

    history_col, button_col = st.columns(
        [3, 1],
        vertical_alignment="center"
    )

    with history_col:

        section_heading(
            "Recent Inspection History",
            "A list of recent inspections and their classification results."
        )

    with button_col:

        if st.button(
            "View All History",
            use_container_width=True
        ):

            st.session_state.page_navigation = "Inspection History"

            st.rerun()

    show_history_table(history[:5])


# ============================================================
# 15. IMAGE INSPECTION
# ============================================================

elif page == "Image Inspection":

    page_heading(
        "fa-regular fa-image",
        "Image Inspection",
        "Upload a PCB image and run the trained CNN classifier."
    )

    render_html("""
        <div class="model-note">

            <b>Inspection Process</b><br>

            1. Upload a PCB image in JPG, JPEG or PNG format.<br>

            2. Review the image preview and file information.<br>

            3. Select Classify PCB to run the CNN model.<br>

            4. Review the predicted class and model output.

        </div>
    """)

    uploaded_file = st.file_uploader(
        "Upload PCB Image",
        type=["jpg", "jpeg", "png"],
        key="pcb_image",
        help="Maximum upload size: 5 MB."
    )

    if uploaded_file is not None:

        if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:

            st.error(
                "File exceeds the 5 MB upload limit."
            )

        else:

            try:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                left_col, right_col = st.columns(
                    [1.05, 0.95],
                    gap="large"
                )

                with left_col:

                    render_html("""
                        <div class="panel-heading">
                            <i class="fa-regular fa-image"></i>
                            Image Preview
                        </div>
                    """)

                    st.image(
                        image,
                        use_container_width=True
                    )

                    render_html(f"""
                        <div class="model-note">

                            <b>File:</b>
                            {html.escape(uploaded_file.name)}

                            <br>

                            <b>Original dimensions:</b>
                            {image.width} × {image.height} pixels

                            <br>

                            <b>Model input:</b>
                            224 × 224 RGB

                        </div>
                    """)

                with right_col:

                    render_html("""
                        <div class="panel-heading">
                            <i class="fa-solid fa-microchip"></i>
                            CNN Classification
                        </div>

                        <div class="panel-description">
                            The image will be resized and processed
                            by the trained model.
                        </div>
                    """)

                    if model_connected:

                        st.success(
                            "CNN model is ready."
                        )

                    else:

                        st.error(
                            "CNN model is unavailable."
                        )

                    if st.button(
                        "Classify PCB",
                        key="classify_pcb",
                        use_container_width=True,
                        disabled=not model_connected
                    ):

                        with st.spinner(
                            "Analysing PCB image..."
                        ):

                            try:

                                result = classify_image(
                                    image,
                                    uploaded_file.name
                                )

                                record_id = save_inspection(
                                    result,
                                    image
                                )

                                result["id"] = record_id

                                st.session_state.latest_result = result

                                st.success(
                                    "Classification completed and saved."
                                )

                            except Exception as error:

                                st.error(
                                    f"Classification failed: {error}"
                                )

                    latest_result = st.session_state.latest_result

                    if latest_result:

                        st.divider()

                        st.markdown(
                            "**Latest Classification Result**"
                        )

                        render_result_badge(
                            latest_result["is_good"]
                        )

                        st.metric(
                            "Model Output",
                            f'{latest_result["score"] * 100:.2f}%'
                        )

                        st.caption(
                            "This is the raw sigmoid output, "
                            "not the model's overall accuracy."
                        )

            except Exception as error:

                st.error(
                    f"Could not open the uploaded image: {error}"
                )

    else:

        st.info(
            "No image selected. Upload a PCB image to begin inspection."
        )

# ============================================================
# PCB VISION
# PART 3/5: CLASSIFICATION RESULTS
# ============================================================


# ============================================================
# 16. CLASSIFICATION RESULTS
# ============================================================

elif page == "Classification Results":

    page_heading(
        "fa-solid fa-chart-pie",
        "Classification Results",
        "Review the latest prediction and classification details."
    )

    latest = get_latest_inspection()

    if latest is None:

        st.info(
            "No classification results available. "
            "Inspect a PCB image first."
        )

    else:

        left, right = st.columns(
            [1.2, 0.8],
            gap="large"
        )

        with left:

            render_html("""
                <div class="panel-heading">
                    <i class="fa-solid fa-clipboard-check"></i>
                    Latest Inspection
                </div>
            """)

            render_result_badge(
                bool(latest["is_good"])
            )

            st.write("")

            render_html(f"""
                <div class="info-label">
                    Image File
                </div>

                <div class="info-value">
                    {html.escape(latest["filename"])}
                </div>

                <br>

                <div class="info-label">
                    Inspection Time
                </div>

                <div class="info-value">
                    {html.escape(latest["timestamp"])}
                </div>
            """)

            if latest["image_thumbnail"]:

                st.write("")

                st.image(
                    latest["image_thumbnail"],
                    width=360
                )

        with right:

            render_html("""
                <div class="panel-heading">
                    <i class="fa-solid fa-gauge-high"></i>
                    Model Output
                </div>
            """)

            st.metric(
                "Raw Sigmoid Output",
                f'{float(latest["score"]) * 100:.2f}%'
            )

            st.progress(
                min(
                    max(float(latest["score"]), 0.0),
                    1.0
                )
            )

            render_html("""
                <div class="model-note">

                    <b>Decision Threshold: 0.5</b><br>

                    Output ≥ 0.5: Good PCB<br>

                    Output &lt; 0.5: Defective PCB<br><br>

                    The displayed value is the model's raw sigmoid
                    output. It should not be interpreted as
                    overall model accuracy.

                </div>
            """)

    st.divider()

    section_heading(
        "Classification Reference",
        "How the model output is mapped to each class."
    )

    good_col, defective_col = st.columns(2)

    with good_col:

        render_html("""
            <div class="panel">

                <div class="panel-heading"
                     style="color:#62e4ad">

                    <i class="fa-solid fa-circle-check"></i>
                    Good PCB

                </div>

                <p class="muted">

                    The model output is greater than or equal
                    to the 0.5 decision threshold.

                </p>

                <b>OUTPUT ≥ 0.5</b>

            </div>
        """)

    with defective_col:

        render_html("""
            <div class="panel">

                <div class="panel-heading"
                     style="color:#ff8797">

                    <i class="fa-solid fa-triangle-exclamation"></i>
                    Defective PCB

                </div>

                <p class="muted">

                    The model output is below the 0.5
                    decision threshold.

                </p>

                <b>OUTPUT &lt; 0.5</b>

            </div>
        """)

# ============================================================
# PCB VISION
# PART 4/5: INSPECTION HISTORY AND DELETE FUNCTIONS
# ============================================================


# ============================================================
# 17. INSPECTION HISTORY
# ============================================================

elif page == "Inspection History":

    page_heading(
        "fa-solid fa-clock-rotate-left",
        "Inspection History",
        "View and manage all saved PCB inspection records."
    )

    history = get_all_inspections()

    total_count = len(history)

    good_count = sum(
        int(item["is_good"])
        for item in history
    )

    defective_count = total_count - good_count

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Total Records",
        total_count
    )

    m2.metric(
        "Good PCB",
        good_count
    )

    m3.metric(
        "Defective PCB",
        defective_count
    )

    st.divider()

    if not history:

        st.info(
            "There are no saved inspection records."
        )

    else:

        section_heading(
            "Saved Inspection Records",
            "Records remain available after closing and reopening the application."
        )

        for item in history:

            with st.container(border=True):

                info_col, result_col, score_col, action_col = st.columns(
                    [2.2, 1.35, 1.0, 0.8],
                    vertical_alignment="center"
                )

                with info_col:

                    st.markdown(
                        f"**{html.escape(item['filename'])}**"
                    )

                    st.caption(
                        item["timestamp"]
                    )

                with result_col:

                    render_result_badge(
                        bool(item["is_good"])
                    )

                with score_col:

                    st.markdown("**Model Output**")

                    st.write(
                        f'{float(item["score"]) * 100:.2f}%'
                    )

                with action_col:

                    if st.button(
                        "Delete",
                        key=f"delete_record_{item['id']}",
                        type="secondary",
                        use_container_width=True
                    ):

                        st.session_state.confirm_delete_id = item["id"]

                        st.rerun()

                if item["image_thumbnail"]:

                    with st.expander("View saved image"):

                        st.image(
                            item["image_thumbnail"],
                            width=260
                        )

                # ------------------------------------------------
                # INDIVIDUAL DELETE CONFIRMATION
                # ------------------------------------------------

                if (
                    st.session_state.confirm_delete_id
                    == item["id"]
                ):

                    st.warning(
                        f"Are you sure you want to delete "
                        f"{item['filename']}?"
                    )

                    yes_col, no_col = st.columns(2)

                    with yes_col:

                        if st.button(
                            "Confirm Delete",
                            key=f"confirm_delete_{item['id']}",
                            type="primary",
                            use_container_width=True
                        ):

                            delete_inspection(
                                item["id"]
                            )

                            st.session_state.confirm_delete_id = None

                            st.success(
                                "Inspection record deleted."
                            )

                            st.rerun()

                    with no_col:

                        if st.button(
                            "Cancel",
                            key=f"cancel_delete_{item['id']}",
                            type="secondary",
                            use_container_width=True
                        ):

                            st.session_state.confirm_delete_id = None

                            st.rerun()

        st.divider()

        # --------------------------------------------------------
        # DELETE ALL HISTORY
        # --------------------------------------------------------

        if st.button(
            "Delete All History",
            type="secondary"
        ):

            st.session_state.confirm_clear_history = True

        if st.session_state.confirm_clear_history:

            st.warning(
                "This action permanently deletes all inspection records."
            )

            yes_col, no_col = st.columns(2)

            with yes_col:

                if st.button(
                    "Confirm Delete All",
                    type="primary",
                    use_container_width=True
                ):

                    delete_all_inspections()

                    st.session_state.confirm_clear_history = False

                    st.session_state.confirm_delete_id = None

                    st.success(
                        "All inspection records deleted."
                    )

                    st.rerun()

            with no_col:

                if st.button(
                    "Cancel",
                    type="secondary",
                    use_container_width=True
                ):

                    st.session_state.confirm_clear_history = False

                    st.rerun()

# ============================================================
# PCB VISION
# PART 5/5: ABOUT, SETTINGS AND FOOTER
# ============================================================


# ============================================================
# 18. ABOUT
# ============================================================

elif page == "About":

    page_heading(
        "fa-solid fa-circle-info",
        "About PCB Vision",
        "System information and classification workflow."
    )

    render_html("""
        <div class="panel">

            <div class="panel-heading">
                <i class="fa-solid fa-microchip"></i>
                PCB Vision AI Inspection System
            </div>

            <p class="muted">

                PCB Vision is a CNN-based image classification
                application designed to analyse printed circuit
                board images and predict whether an image belongs
                to the Good PCB or Defective PCB class.

            </p>

        </div>
    """)

    a, b = st.columns(2)

    with a:

        render_html("""
            <div class="panel">

                <div class="panel-heading">
                    <i class="fa-solid fa-gears"></i>
                    Model Configuration
                </div>

                <p class="muted">

                    Architecture: Convolutional Neural Network (CNN)<br>

                    Input: 224 × 224 RGB image<br>

                    Output: Sigmoid score<br>

                    Threshold: 0.5

                </p>

            </div>
        """)

    with b:

        render_html("""
            <div class="panel">

                <div class="panel-heading">
                    <i class="fa-solid fa-database"></i>
                    Data Management
                </div>

                <p class="muted">

                    Inspection metadata and compressed image previews
                    are stored in a local SQLite database.

                    Records can be reviewed and deleted through
                    the Inspection History page.

                </p>

            </div>
        """)


# ============================================================
# 19. SETTINGS
# ============================================================

elif page == "Settings":

    page_heading(
        "fa-solid fa-gear",
        "Settings",
        "Application information and local data management."
    )

    st.markdown("### Application Information")

    st.markdown(f"""
    **Application:** PCB Vision AI Inspection System

    **Model file:** `{MODEL_PATH.name}`

    **Database file:** `{DB_PATH.name}`

    **Maximum upload size:** {MAX_UPLOAD_MB} MB

    **Decision threshold:** {DECISION_THRESHOLD}
    """)

    st.divider()

    st.markdown("### Model Availability")

    if model_connected:

        st.success(
            "CNN model is loaded and ready."
        )

    else:

        st.error(
            f"CNN model unavailable: {model_error}"
        )

    st.divider()

    st.markdown("### Database Information")

    history = get_all_inspections()

    st.metric(
        "Saved Inspection Records",
        len(history)
    )

    st.caption(
        "The database is stored locally beside app.py."
    )


# ============================================================
# 20. FOOTER
# ============================================================

render_html("""
    <div class="footer">

        <b>PCB VISION</b><br>

        CNN-Based PCB Defect Classification System<br>

        Computer Vision Mini Project

    </div>
""")


# ============================================================
# END OF APPLICATION
# ============================================================