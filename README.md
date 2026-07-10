# 🫁 Chest X-Ray Pneumonia Detector

A deep learning web app that classifies chest X-ray images as **NORMAL** or **PNEUMONIA**, built with TensorFlow/Keras (MobileNetV2 transfer learning) and deployed with Streamlit.

🔗 **Live demo:** [add your Streamlit Cloud URL here once deployed]

---

## What's in this repo

| File | Description |
|---|---|
| `app.py` | Streamlit web app — upload an X-ray, get a prediction |
| `pneumonia_model.h5` | Trained CNN model (MobileNetV2 backbone, fine-tuned) |
| `requirements.txt` | Python dependencies |

---

## Dataset

**[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)** by Paul Mooney on Kaggle — 5,863 labeled JPEG images across `NORMAL` and `PNEUMONIA` classes.

## Model

- **Backbone:** MobileNetV2, pretrained on ImageNet
- **Head:** GlobalAveragePooling → BatchNorm → Dense(128, relu) → Dropout(0.4) → Dense(1, sigmoid)
- **Training:** Two-phase transfer learning (frozen feature extraction, then fine-tuning last 30 layers) on Kaggle's free GPU, with class-weighting to correct for dataset imbalance and image augmentation (rotation, shift, zoom, flip)
- **Typical results:** ~90–93% test accuracy, AUC ~0.95+

The full training notebook and step-by-step Kaggle instructions are kept separately — this app only needs the pre-trained `pneumonia_model.h5` to run.

---

## Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
streamlit run app.py
```

Open the URL it prints (usually `http://localhost:8501`), upload a chest X-ray (JPEG/PNG), and view the prediction with a confidence score.

---

## Deploy your own copy (Streamlit Community Cloud, free)

1. Fork or push this repo to your own GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, and main file `app.py`.
4. Click **Deploy**.

> **Note:** If the deploy fails during dependency install, it's usually a disk-space or Python-version mismatch on the free tier. In your app's **Settings → General**, try pinning Python to **3.11**, and keep `tensorflow-cpu` (not the full `tensorflow` package) in `requirements.txt` to keep the install lightweight.

---

## ⚠️ Disclaimer

This project is for **educational/demo purposes only**. It is **not a medical device** and has not been clinically validated. Do not use it for actual diagnosis — always consult a qualified radiologist or physician.

---

## Tech stack

`TensorFlow` / `Keras` · `MobileNetV2` · `Streamlit` · `Kaggle` (training) · `Python`
