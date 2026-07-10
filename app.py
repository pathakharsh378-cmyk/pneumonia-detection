"""
Pneumonia Detection from Chest X-Rays — Streamlit App
--------------------------------------------------------
Loads the model trained in `pneumonia_training_kaggle.ipynb`
(pneumonia_model.h5) and predicts NORMAL vs PNEUMONIA for an
uploaded chest X-ray image.

Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push this repo (app.py, requirements.txt, pneumonia_model.h5) to GitHub.
    2. Go to https://share.streamlit.io -> "New app" -> pick the repo -> app.py -> Deploy.
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Pneumonia Detector — Chest X-Ray",
    page_icon="🫁",
    layout="centered",
)

MODEL_PATH = "pneumonia_model.h5"
IMG_SIZE = (224, 224)


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image).astype("float32")
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image):
    x = preprocess_image(image)
    prob = float(model.predict(x, verbose=0)[0][0])  # P(PNEUMONIA), class 1
    label = "PNEUMONIA" if prob > 0.5 else "NORMAL"
    confidence = prob if prob > 0.5 else 1 - prob
    return label, confidence, prob


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("🫁 Chest X-Ray Pneumonia Detector")
st.write(
    "Upload a chest X-ray image and a deep learning model (MobileNetV2, "
    "fine-tuned) will predict whether it shows signs of **pneumonia** or "
    "looks **normal**."
)

st.warning(
    "⚠️ **Not a medical device.** This is an educational/demo project. "
    "Do not use it for real diagnosis — always consult a qualified "
    "radiologist or physician.",
    icon="⚠️",
)

model = load_model(MODEL_PATH)

if model is None:
    st.error(
        f"Model file `{MODEL_PATH}` not found. Train it using "
        "`pneumonia_training_kaggle.ipynb` on Kaggle, download the "
        "`pneumonia_model.h5` file, and place it in this app's folder "
        "(same directory as `app.py`)."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image (JPEG/PNG)", type=["jpg", "jpeg", "png"]
)

col1, col2 = st.columns(2)

sample = st.checkbox("No image handy? Use a sample-style placeholder note instead")

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    with col1:
        st.image(image, caption="Uploaded X-ray", use_container_width=True)

    with st.spinner("Analyzing..."):
        label, confidence, raw_prob = predict(model, image)

    with col2:
        if label == "PNEUMONIA":
            st.error(f"### Prediction: {label}")
        else:
            st.success(f"### Prediction: {label}")

        st.metric("Confidence", f"{confidence * 100:.1f}%")
        st.progress(min(max(raw_prob, 0.0), 1.0))
        st.caption(f"Raw model output (P = pneumonia): {raw_prob:.4f}")

    st.divider()
    st.subheader("How to read this")
    st.write(
        "- The model outputs a probability between 0 and 1.\n"
        "- Values **> 0.5** are classified as **PNEUMONIA**, values "
        "**≤ 0.5** as **NORMAL**.\n"
        "- Confidence is how far the probability sits from the 0.5 "
        "decision boundary."
    )
else:
    st.info("Upload an image above to get a prediction.")

st.divider()
with st.expander("About this project"):
    st.markdown(
        """
        - **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
          on Kaggle (5,863 labeled images: NORMAL / PNEUMONIA).
        - **Model:** MobileNetV2 backbone pretrained on ImageNet, fine-tuned
          in two phases (frozen feature extraction, then partial unfreeze)
          on the chest X-ray dataset.
        - **Training:** Done on Kaggle notebooks with a free GPU — see
          `pneumonia_training_kaggle.ipynb`.
        - **Deployment:** This Streamlit app loads the saved `.h5` model
          and runs inference on uploaded images.
        """
    )
