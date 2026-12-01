import os
import time
from PIL import Image

import streamlit as st
import numpy as np
import torch
from torchvision import transforms

from model import FlowerCNN


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Flower Detector",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# FLOWER INFORMATION
# ============================================================

FLOWER_INFO = {
    "daisy": {
        "name": "Daisy",
        "scientific_name": "Bellis perennis",
        "family": "Asteraceae",
        "season": "Spring to Autumn",
        "about": "Daisies are simple composite flowers with white petals surrounding a bright yellow center. They are hardy perennials found across meadows and gardens."
    },
    "dandelion": {
        "name": "Dandelion",
        "scientific_name": "Taraxacum officinale",
        "family": "Asteraceae",
        "season": "Spring to Summer",
        "about": "Dandelions feature bright golden-yellow flower heads that transform into round, white seed puffs (clocks) that disperse easily in the wind."
    },
    "rose": {
        "name": "Rose",
        "scientific_name": "Rosa",
        "family": "Rosaceae",
        "season": "Late Spring to Autumn",
        "about": "Roses are classic woody flowering plants known for layered petals, pleasant fragrance, and thorny stems. They are cultivated worldwide in many colors."
    },
    "sunflower": {
        "name": "Sunflower",
        "scientific_name": "Helianthus annuus",
        "family": "Asteraceae",
        "season": "Summer to Early Autumn",
        "about": "Sunflowers are tall annual plants with large yellow petals surrounding a broad central disc of seeds. Young sunflowers turn to face the sun throughout the day."
    },
    "tulip": {
        "name": "Tulip",
        "scientific_name": "Tulipa",
        "family": "Liliaceae",
        "season": "Spring",
        "about": "Tulips are cup-shaped spring-blooming perennials that grow from bulbs. They are famous for their smooth, symmetrical petals and vibrant colors."
    }
}


# ============================================================
# HIGH CONTRAST & READABILITY STYLING
# ============================================================

st.markdown("""
<style>
    /* Force high-contrast, clean light canvas */
    .stApp {
        background-color: #f8fafc !important;
        color: #0f172a !important;
    }

    .main .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1100px !important;
    }

    /* Force text colors everywhere to prevent background blending */
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: #0f172a;
    }

    /* Header Container */
    .app-header {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    }

    .app-title {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
        margin: 0 0 0.3rem 0 !important;
        line-height: 1.2 !important;
        letter-spacing: -0.02em;
    }

    .app-subtitle {
        font-size: 1.05rem !important;
        color: #334155 !important;
        margin: 0 !important;
        font-weight: 500 !important;
    }

    /* Content Cards */
    .content-box {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
        margin-bottom: 1rem;
    }

    .box-title {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
        margin-bottom: 1rem !important;
        border-bottom: 2px solid #f1f5f9;
        padding-bottom: 0.5rem;
    }

    /* Result Card */
    .result-card {
        background: #f0fdf4 !important;
        border: 2px solid #86efac !important;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }

    .flower-title {
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        color: #14532d !important;
        margin: 0 !important;
        line-height: 1.1 !important;
    }

    .scientific-title {
        font-size: 1.05rem !important;
        font-style: italic !important;
        color: #166534 !important;
        margin-top: 0.2rem !important;
        margin-bottom: 0.5rem !important;
        font-weight: 600 !important;
    }

    .confidence-badge {
        display: inline-block;
        background: #15803d !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 0.35rem 0.85rem !important;
        border-radius: 6px;
    }

    .result-description {
        color: #1e293b !important;
        font-size: 0.95rem !important;
        margin: 0.75rem 0 0 0 !important;
        line-height: 1.5 !important;
    }

    /* Probability Bars */
    .prob-row {
        margin-bottom: 0.75rem;
    }

    .prob-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #0f172a !important;
        margin-bottom: 0.25rem;
    }

    .prob-labels span {
        color: #0f172a !important;
    }

    .prob-bar-bg {
        background: #e2e8f0 !important;
        border-radius: 6px;
        height: 12px;
        width: 100%;
        overflow: hidden;
    }

    .prob-bar-fill {
        height: 12px;
        border-radius: 6px;
        transition: width 0.3s ease;
    }

    /* Stat Chips */
    .stat-chip {
        background: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px;
        padding: 0.6rem 0.75rem;
        text-align: center;
    }

    .stat-chip-val {
        font-size: 1.15rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }

    .stat-chip-lbl {
        font-size: 0.78rem !important;
        color: #475569 !important;
        text-transform: uppercase;
        font-weight: 600 !important;
    }

    /* Buttons */
    div.stButton > button {
        background-color: #0f766e !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        border-radius: 6px !important;
        border: none !important;
        padding: 0.45rem 0.85rem !important;
    }

    div.stButton > button:hover {
        background-color: #115e59 !important;
        color: #ffffff !important;
    }

    /* File uploader override */
    [data-testid="stFileUploader"] label {
        color: #0f172a !important;
        font-weight: 600 !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 2px dashed #94a3b8 !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #334155 !important;
    }

    /* Expander & Metrics */
    details summary {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING & INFERENCE
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_flower_cnn.pth")
FLOWERS_DIR = os.path.join(BASE_DIR, "flowers")


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(MODEL_PATH):
        return None, None, None, device

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    classes = checkpoint.get("classes", ["daisy", "dandelion", "rose", "sunflower", "tulip"])

    model = FlowerCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return model, classes, transform, device


model, class_names, transform, device = get_model()


def predict(image):
    if model is None:
        return None, 0.0

    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    start_time = time.perf_counter()
    with torch.no_grad():
        with torch.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=(device.type == "cuda")
        ):
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    results = sorted(
        [(class_names[i], float(probs[i])) for i in range(len(class_names))],
        key=lambda x: x[1],
        reverse=True
    )
    return results, latency_ms


# ============================================================
# SAMPLE IMAGES
# ============================================================

def get_sample_images():
    samples = {}
    if os.path.isdir(FLOWERS_DIR):
        for c in ["daisy", "dandelion", "rose", "sunflower", "tulip"]:
            folder = os.path.join(FLOWERS_DIR, c)
            if os.path.isdir(folder):
                files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
                if files:
                    samples[c] = os.path.join(folder, files[0])
    return samples


samples = get_sample_images()


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="app-header">
    <div class="app-title">Flower Detector</div>
    <div class="app-subtitle">Upload a photo or choose a sample flower to detect the species with confidence scores.</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# MAIN CONTENT (SIMPLE 2-COLUMN LAYOUT)
# ============================================================

col_left, col_right = st.columns([1, 1], gap="large")

# Session state initialization
if "active_image" not in st.session_state:
    if "rose" in samples:
        st.session_state["active_image"] = Image.open(samples["rose"])
        st.session_state["active_name"] = "Sample: Rose"
    elif "daisy" in samples:
        st.session_state["active_image"] = Image.open(samples["daisy"])
        st.session_state["active_name"] = "Sample: Daisy"
    else:
        st.session_state["active_image"] = None
        st.session_state["active_name"] = None

with col_left:
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown('<div class="box-title">Choose or Upload Image</div>', unsafe_allow_html=True)

    # File uploader
    uploaded = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    if uploaded is not None:
        st.session_state["active_image"] = Image.open(uploaded)
        st.session_state["active_name"] = uploaded.name

    # Quick test sample buttons
    if samples:
        st.markdown("<div style='font-size: 0.9rem; color: #1e293b; font-weight: 700; margin: 1rem 0 0.4rem 0;'>Or select a test sample flower:</div>", unsafe_allow_html=True)
        btn_cols = st.columns(len(samples))
        for i, (name, path) in enumerate(samples.items()):
            with btn_cols[i]:
                if st.button(name.capitalize(), key=f"btn_{name}", use_container_width=True):
                    st.session_state["active_image"] = Image.open(path)
                    st.session_state["active_name"] = f"Sample: {name.capitalize()}"
                    st.rerun()

    # Image preview
    if st.session_state["active_image"] is not None:
        st.markdown("<div style='margin-top: 1.25rem;'>", unsafe_allow_html=True)
        st.image(
            st.session_state["active_image"],
            caption=st.session_state.get("active_name", "Selected Image"),
            use_container_width=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


with col_right:
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown('<div class="box-title">Detection Results</div>', unsafe_allow_html=True)

    if st.session_state["active_image"] is None:
        st.info("Please upload an image or select a sample flower from the left.")
    elif model is None:
        st.error("Model weights file (best_flower_cnn.pth) was not found. Please run python model.py first.")
    else:
        results, latency = predict(st.session_state["active_image"])
        top_name, top_prob = results[0]
        top_info = FLOWER_INFO.get(top_name, {})

        # Main detection card
        st.markdown(f"""
        <div class="result-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <div class="flower-title">{top_info.get('name', top_name.capitalize())}</div>
                    <div class="scientific-title">{top_info.get('scientific_name', '')}</div>
                </div>
                <div>
                    <span class="confidence-badge">{top_prob * 100:.1f}% Match</span>
                </div>
            </div>
            <div class="result-description">
                {top_info.get('about', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Probabilities breakdown
        st.markdown("<div style='font-size: 0.95rem; font-weight: 700; color: #0f172a; margin-bottom: 0.75rem;'>Class Probabilities</div>", unsafe_allow_html=True)

        for name, prob in results:
            percentage = prob * 100.0
            is_top = (name == top_name)
            fill_color = "#16a34a" if is_top else "#94a3b8"
            font_weight = "700" if is_top else "500"
            display_name = FLOWER_INFO.get(name, {}).get("name", name.capitalize())

            st.markdown(f"""
            <div class="prob-row">
                <div class="prob-labels">
                    <span style="font-weight: {font_weight}; color: #0f172a;">{display_name}</span>
                    <span style="font-weight: {font_weight}; color: #0f172a;">{percentage:.1f}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {percentage}%; background-color: {fill_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Quick details row
        st.markdown("<div style='margin-top: 1.25rem;'></div>", unsafe_allow_html=True)
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.markdown(f"""
            <div class="stat-chip">
                <div class="stat-chip-val">{top_info.get('family', '-')}</div>
                <div class="stat-chip-lbl">Family</div>
            </div>
            """, unsafe_allow_html=True)
        with info_col2:
            st.markdown(f"""
            <div class="stat-chip">
                <div class="stat-chip-val">{top_info.get('season', '-')}</div>
                <div class="stat-chip-lbl">Bloom Season</div>
            </div>
            """, unsafe_allow_html=True)
        with info_col3:
            st.markdown(f"""
            <div class="stat-chip">
                <div class="stat-chip-val">{latency:.1f} ms</div>
                <div class="stat-chip-lbl">Inference Time</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# SIMPLE ACCORDION: MODEL ACCURACY & PERFORMANCE
# ============================================================

with st.expander("Model Training & Accuracy Details"):
    st.markdown("""
    <div style="color: #0f172a; margin-bottom: 0.75rem;">
        This model was trained on 4,317 flower images across 5 classes (Daisy, Dandelion, Rose, Sunflower, Tulip) 
        using a custom Convolutional Neural Network with PyTorch.
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Final Test Accuracy", "74.42%")
    with m2:
        st.metric("Best Validation Accuracy", "71.25%")
    with m3:
        st.metric("Parameters", "1.24 Million")

    # Display graphs if they exist
    cm_path = os.path.join(BASE_DIR, "confusion_matrix.png")
    acc_path = os.path.join(BASE_DIR, "accuracy_curve.png")
    loss_path = os.path.join(BASE_DIR, "loss_curve.png")

    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
    with img_col2:
        if os.path.exists(acc_path):
            st.image(acc_path, caption="Accuracy Curve", use_container_width=True)
    with img_col3:
        if os.path.exists(loss_path):
            st.image(loss_path, caption="Loss Curve", use_container_width=True)
