import io
import os
import json
import subprocess
import sys
from pathlib import Path
import joblib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from image_processing import (
    to_rgb, to_gray, enhance_image, apply_filter, fft_spectrum,
    frequency_filter, segment_image, morphology, extract_features
)
MODEL_PATH = Path(__file__).parent / "defect_classifier.joblib"
INFO_PATH = Path(__file__).parent / "model_info.json"
st.set_page_config(page_title="AI Surface Defect Analysis", page_icon="🔍", layout="wide")
st.title("AI-Based Intelligent Image Processing and Analysis System")
st.caption("Digital Image Processing • Surface Defect Analysis • Machine Learning")

# First launch automatically downloads NEU-CLS and trains the classifier.
MODEL_PATH = Path(__file__).parent / "models" / "defect_classifier.joblib"
INFO_PATH = Path(__file__).parent / "models" / "model_info.json"
if not MODEL_PATH.exists():
    with st.spinner("First-time setup: downloading the NEU dataset and training the AI model. This may take several minutes. Keep this page open..."):
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "setup_model.py")],
                cwd=str(Path(__file__).parent), capture_output=True, text=True, timeout=1200
            )
            if result.returncode == 0 and MODEL_PATH.exists():
                st.success("Dataset downloaded and AI model trained successfully. The model is ready!")
                with st.expander("See training log"):
                    st.code(result.stdout[-12000:] if result.stdout else "Training completed.")
            else:
                st.error("Automatic setup could not finish. Image-processing tools remain available; AI classification will be unavailable until setup succeeds.")
                with st.expander("Setup details — share this with me if you need help"):
                    st.code((result.stdout or "")[-5000:] + "\n" + (result.stderr or "")[-5000:])
        except Exception as exc:
            st.error(f"Automatic setup could not finish: {exc}")
            st.info("Check your internet connection, close this app, and run RUN_APP.bat again.")


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

def show_image(title, arr, caption=None):
    st.subheader(title)
    st.image(arr, use_container_width=True, caption=caption)

uploaded = st.sidebar.file_uploader(
    "Upload a surface image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)
st.sidebar.markdown("---")
st.sidebar.info("For best results, upload a clear image similar to the images used to train the classifier.")

if uploaded is None:
    st.info("Upload an image from the left panel to begin the image-processing workflow.")
    st.markdown("""
    ### Available modules
    - Image validation and RGB/grayscale/HSV conversion
    - Contrast enhancement and histogram visualization
    - Mean, Gaussian, median and bilateral filtering
    - Sharpening and Fourier frequency analysis
    - Low-pass/high-pass filtering and JPEG compression demonstration
    - Threshold segmentation, Sobel/Canny edges and morphology
    - HOG, GLCM and colour histogram feature extraction
    - Trained machine-learning classification (when a model is available)
    """)
    st.stop()

try:
    pil = Image.open(uploaded).convert("RGB")
    rgb = to_rgb(np.array(pil))
except Exception as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

h, w = rgb.shape[:2]
if h < 16 or w < 16:
    st.error("Image is too small. Upload an image at least 16 × 16 pixels.")
    st.stop()

st.success(f"Image loaded successfully • {w} × {h} pixels • RGB • {uploaded.name}")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Input & Enhancement", "2. Filtering", "3. Frequency & Compression",
    "4. Segmentation", "5. Feature Extraction", "6. AI Classification"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        show_image("Original image", rgb)
    gray = to_gray(rgb)
    enhanced = enhance_image(gray, st.selectbox("Enhancement method", ["CLAHE", "Histogram Equalization", "No Enhancement"]))
    with c2:
        show_image("Grayscale / enhanced image", enhanced)
    fig, ax = plt.subplots()
    ax.hist(gray.ravel(), bins=256, range=(0, 256))
    ax.set_title("Grayscale intensity histogram")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    method = st.selectbox("Filtering operation", ["Gaussian", "Median", "Mean", "Bilateral", "Sharpen"])
    k = st.select_slider("Kernel size", options=[3, 5, 7, 9], value=5)
    filtered = apply_filter(gray, method, k)
    c1, c2 = st.columns(2)
    with c1:
        show_image("Original grayscale", gray)
    with c2:
        show_image(f"{method} result", filtered)

with tab3:
    spectrum = fft_spectrum(gray)
    c1, c2 = st.columns(2)
    with c1:
        show_image("Fourier magnitude spectrum", spectrum)
    with c2:
        radius = st.slider("Frequency-filter radius", 5, 80, 25)
        ftype = st.radio("Frequency filter", ["Low-pass", "High-pass"], horizontal=True)
        freq_result = frequency_filter(gray, radius, ftype)
        show_image(f"{ftype} reconstruction", freq_result)
    quality = st.slider("JPEG compression quality", 5, 100, 45)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    st.image(decoded, caption=f"JPEG compression demonstration • quality {quality}/100", use_container_width=True)
    st.caption(f"Compressed file size: {len(encoded):,} bytes")

with tab4:
    threshold_method = st.selectbox("Segmentation method", ["Otsu", "Adaptive", "Manual"])
    threshold_value = st.slider("Manual threshold", 0, 255, 127)
    mask = segment_image(gray, threshold_method, threshold_value)
    edge_method = st.radio("Edge detector", ["Canny", "Sobel"], horizontal=True)
    if edge_method == "Canny":
        edges = cv2.Canny(gray, 60, 150)
    else:
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.convertScaleAbs(cv2.magnitude(sx, sy))
    morph = morphology(mask, st.selectbox("Morphological operation", ["Opening", "Closing", "Erosion", "Dilation"]))
    c1, c2, c3 = st.columns(3)
    with c1: show_image("Binary segmentation", mask)
    with c2: show_image(f"{edge_method} edges", edges)
    with c3: show_image("Morphological result", morph)

with tab5:
    features = extract_features(rgb)
    feature_df = pd.DataFrame([features]).T.reset_index()
    feature_df.columns = ["Feature", "Value"]
    st.dataframe(feature_df, use_container_width=True, height=400)
    st.metric("Number of extracted features", len(features))
    st.download_button("Download extracted features (CSV)", feature_df.to_csv(index=False), "image_features.csv", "text/csv")

with tab6:
    model = load_model()
    if model is None:
        st.warning("The trained classifier is not available yet. Please check the first-time setup message at the top of this page. The image-processing modules above still work.")
    else:
        if st.button("Classify uploaded image", type="primary"):
            vector = extract_features(rgb)
            expected = list(model["feature_names"])
            x = pd.DataFrame([[vector.get(name, 0.0) for name in expected]], columns=expected)
            prediction = model["pipeline"].predict(x)[0]
            st.success(f"Predicted surface category: **{prediction}**")
            if hasattr(model["pipeline"], "predict_proba"):
                probs = model["pipeline"].predict_proba(x)[0]
                prob_df = pd.DataFrame({"Class": model["pipeline"].classes_, "Probability": probs}).sort_values("Probability", ascending=False)
                st.dataframe(prob_df, use_container_width=True)
                fig, ax = plt.subplots()
                ax.bar(prob_df["Class"], prob_df["Probability"])
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title("Class probability")
                plt.xticks(rotation=30, ha="right")
                st.pyplot(fig)
                plt.close(fig)
            st.caption("Prediction is an academic demonstration for the categories represented in the training dataset, not a certified industrial inspection result.")
