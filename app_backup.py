import streamlit as st
from PIL import Image
import tensorflow as tf
import numpy as np

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model("pcb_cnn_restored.keras", compile=False)

model = load_cnn_model()

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="PCB Vision | Defect Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. THEME: SAGE GREEN + CREAM
# ==========================================
st.markdown("""
<style>
    .stApp {
        background: #F7F6F0;
        color: #263D35;
    }

    [data-testid="stHeader"] {
        background: #F7F6F0;
    }

    .block-container {
        max-width: 1450px;
        padding: 1.8rem 2rem 2rem;
    }

    [data-testid="stSidebar"] {
        background: #E8F0E8;
        border-right: 1px solid #D1DED2;
    }

    [data-testid="stSidebar"] * {
        color: #315C50;
    }

    [data-testid="stSidebar"] hr {
        border-color: #CCD9CE;
    }

    .hero {
        background: linear-gradient(120deg, #315C50, #477666);
        padding: 28px 32px;
        border-radius: 18px;
        border: 1px solid #537E6D;
        margin-bottom: 24px;
    }

    .eyebrow {
        color: #F0D7A5;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .hero h1 {
        color: #FFFFFF;
        font-size: clamp(25px, 3vw, 36px);
        margin: 10px 0;
    }

    .hero p {
        color: #E5EEE7;
        font-size: 14px;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .metric-card, .section-card {
        background: #FFFFFF;
        border: 1px solid #DCE6DC;
        border-radius: 15px;
        padding: 19px;
        box-shadow: 0 3px 12px rgba(49, 92, 80, 0.04);
    }

    .metric-card {
        min-height: 100px;
    }

    .metric-label {
        color: #647B6E;
        font-size: 11px;
        letter-spacing: 1px;
    }

    .metric-value {
        color: #315C50;
        font-size: 20px;
        font-weight: 700;
        margin-top: 9px;
    }

    .section-card {
        margin-bottom: 12px;
    }

    .section-title {
        color: #315C50;
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .muted {
        color: #64766B;
        font-size: 13px;
        line-height: 1.7;
    }

    .info-card {
        background: #F0F4ED;
        border: 1px solid #D8E3D5;
        border-radius: 11px;
        padding: 13px;
        margin-bottom: 9px;
    }

    .info-label {
        color: #718176;
        font-size: 11px;
        margin-bottom: 5px;
    }

    .info-value {
        color: #315C50;
        font-size: 15px;
        font-weight: 600;
        overflow-wrap: anywhere;
    }

    .status-pending {
        background: #FFF6DF;
        border: 1px solid #E8D39E;
        color: #795B22;
        padding: 16px;
        border-radius: 12px;
        font-size: 13px;
        line-height: 1.7;
    }

    .workflow-step {
        display: flex;
        align-items: flex-start;
        gap: 12px;
        padding: 10px 0;
        border-bottom: 1px solid #E8EDE5;
        color: #526B5D;
        font-size: 13px;
        line-height: 1.6;
    }

    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 27px;
        height: 27px;
        border-radius: 50%;
        background: #E8F0E8;
        color: #315C50;
        font-weight: 700;
    }

    [data-testid="stFileUploader"] {
        background: #EEF3EC;
        border: 1px dashed #A9BEAA;
        border-radius: 13px;
        padding: 13px;
    }

    [data-testid="stFileUploader"] label {
        color: #315C50 !important;
    }

    [data-testid="stFileUploader"] small {
        color: #64766B !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF;
        border: 1px solid #D7E2D6;
        border-radius: 10px;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #DCE6DC;
    }

    div.stButton > button {
        border-radius: 9px;
        min-height: 40px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"] {
        background: #315C50;
        color: #FFFFFF;
        border: 1px solid #315C50;
        width: 100%;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #477666;
        border-color: #477666;
        color: #FFFFFF;
    }

    [data-testid="stAlert"] {
        border-radius: 11px;
    }

    [data-testid="stCaptionContainer"] {
        color: #718176;
    }

    hr {
        border-color: #DCE5DB;
    }

    footer {
        visibility: hidden;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1rem;
        }

        .hero {
            padding: 21px;
        }
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("## 🔬 PCB VISION")
    st.caption("COMPUTER VISION SYSTEM")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Dashboard")
    st.markdown("🖼️ Image Inspection")
    st.markdown("📊 Classification Results")

    st.divider()
    st.markdown("### System Status")
    st.markdown("🟢 **AI Model: Connected**")
    st.caption("CNN model loaded successfully. Ready for PCB classification.")

    st.divider()
    st.caption("Computer Vision Mini Project")

# ==========================================
# 4. HEADER
# ==========================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-POWERED QUALITY INSPECTION</div>
    <h1>PCB Defect Classification</h1>
    <p>
        Inspect printed circuit board images using a computer
        vision workflow. Upload an image to get started.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 5. SUMMARY CARDS
# ==========================================
c1, c2, c3 = st.columns(3, gap="medium")

with c1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">INSPECTION MODE</div>
        <div class="metric-value">Image-based</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">PLANNED CLASSES</div>
        <div class="metric-value">2 Classes*</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL STATUS</div>
        <div class="metric-value">Pending</div>
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "*Good and Defective are planned labels. "
    "Confirm the final classes with the model developer."
)

st.write("")

# ==========================================
# 6. MAIN WORKSPACE
# ==========================================
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown("""
    <div class="section-card">
        <div class="section-title">🖼️ Image Inspection</div>
        <div class="muted">
            Upload a PCB image in JPG, JPEG or PNG format.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a PCB image",
        type=["jpg", "jpeg", "png"],
        key="pcb_uploader"
    )

    image = None

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            width, height = image.size
            size_kb = len(uploaded_file.getvalue()) / 1024
            file_format = uploaded_file.name.rsplit(".", 1)[-1].upper()

            st.image(
                image,
                caption="Uploaded PCB Image",
                width="stretch"
            )

            st.success("Image uploaded successfully.")

            st.markdown("""
            <div class="section-card">
                <div class="section-title">📋 Image Information</div>
                <div class="muted">Image file details</div>
            </div>
            """, unsafe_allow_html=True)

            a, b = st.columns(2, gap="small")

            with a:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-label">FILE FORMAT</div>
                    <div class="info-value">{file_format}</div>
                </div>
                <div class="info-card">
                    <div class="info-label">IMAGE WIDTH</div>
                    <div class="info-value">{width} px</div>
                </div>
                """, unsafe_allow_html=True)

            with b:
                st.markdown(f"""
                <div class="info-card">
                    <div class="info-label">FILE SIZE</div>
                    <div class="info-value">{size_kb:.2f} KB</div>
                </div>
                <div class="info-card">
                    <div class="info-label">IMAGE HEIGHT</div>
                    <div class="info-value">{height} px</div>
                </div>
                """, unsafe_allow_html=True)

            if st.button("🗑️ Remove Image", key="remove_image"):
                st.session_state["pcb_uploader"] = None
                st.rerun()

        except Exception:
            st.error(
                "Unable to read this image. "
                "Please upload another image."
            )
    else:
        st.info("Upload a PCB image to see its preview and details.")

with right:
    st.markdown("""
    <div class="section-card">
        <div class="section-title">📊 Classification Results</div>
        <div class="muted">
            Actual prediction details will appear here
            after CNN model integration.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("No image selected yet.")
    else:
        st.markdown("""
        <div class="status-pending">
            <strong>⏳ MODEL NOT CONNECTED</strong><br><br>
            Your image is ready for inspection, but no actual
            classification has been performed. The trained CNN
            model is required to generate a prediction.
        </div>
        """, unsafe_allow_html=True)

        st.write("")
if st.button(
    "🔵 Classify PCB",
    type="primary"
):
    if uploaded_file is None:
        st.warning("Please upload a PCB image first.")
    else:
        try:
            # Prepare the uploaded image
            image = Image.open(uploaded_file).convert("RGB")
            image = image.resize((224, 224))

            # Convert image to a NumPy array
            image_array = np.array(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            # Make prediction using the CNN model
            prediction = model.predict(image_array, verbose=0)
            score = float(np.asarray(prediction).reshape(-1)[0])

            # Display prediction result
            st.subheader("PCB Classification Result")
            st.write(f"Raw prediction score: {score:.4f}")

            if score >= 0.5:
                st.success("Prediction: Good PCB")
            else:
                st.error("Prediction: Defective PCB")

        except Exception as e:
            st.error(f"Classification failed: {e}")

    st.write("")

    st.markdown("""
    <div class="section-card">
        <div class="section-title">⚙️ Inspection Workflow</div>

        <div class="workflow-step">
            <span class="step-number">1</span>
            <span>Upload a PCB image</span>
        </div>

        <div class="workflow-step">
            <span class="step-number">2</span>
            <span>Review image information</span>
        </div>

        <div class="workflow-step">
            <span class="step-number">3</span>
            <span>Process the image using the trained CNN</span>
        </div>

        <div class="workflow-step">
            <span class="step-number">4</span>
            <span>Display the classification result</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card">
        <div class="section-title">🌱 Project Goal</div>
        <div class="muted">
            Support PCB quality inspection through image-based
            classification and computer vision.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 7. FOOTER
# ==========================================
st.divider()

st.markdown(
    "<div style='text-align:center;color:#718176;"
    "font-size:12px;padding:10px;'>"
    "PCB VISION · COMPUTER VISION MINI PROJECT"
    "</div>",
    unsafe_allow_html=True
)
