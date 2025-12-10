# app/streamlit_app.py
import streamlit as st
import joblib
import os
import re

# ===========================
# Model paths
# ===========================
BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))

VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.joblib")

# If models missing, show friendly error in the Streamlit UI and stop
if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(MODEL_PATH):
    st.set_page_config(page_title="Fake News Detector", layout="centered")
    st.title("📰 Fake News Detector")
    st.error("Model files not found in ../models. Make sure tfidf_vectorizer.joblib and fake_news_model.joblib exist.")
    st.write("Tip: Place the two joblib files inside the `models/` folder at the project root.")
    st.stop()

# Load vectorizer and model
tfidf = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)

# ===========================
# Cleaning function
# ===========================
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ===========================
# Streamlit UI
# ===========================
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detector")
st.write("Paste a news headline or article and click Predict.")

input_text = st.text_area("Paste text here:", height=250)

if st.button("Predict"):
    if not input_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(input_text)
        vect = tfidf.transform([cleaned])
        pred = model.predict(vect)[0]
        proba = model.predict_proba(vect)[0].max() if hasattr(model, "predict_proba") else None

        label = "FAKE ❌" if pred == 1 else "REAL ✅"
        st.subheader(f"Prediction: {label}")
        if proba is not None:
            st.write(f"Confidence: **{proba*100:.2f}%**")
