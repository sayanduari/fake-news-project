# app/app.py
import os
import joblib
import re

# Robust paths: locate models relative to this script
BASE_DIR = os.path.dirname(__file__)            # fake-news-project/app
MODELS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))

VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.joblib")

# Load vectorizer and model
tfidf = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict(text: str):
    cleaned = clean_text(text)
    vect = tfidf.transform([cleaned])
    pred = model.predict(vect)[0]
    proba = model.predict_proba(vect)[0].max() if hasattr(model, "predict_proba") else None
    return pred, proba

if __name__ == "__main__":
    print("Simple Fake News Detector (type 'exit' to quit)\n")
    while True:
        user_input = input("Enter news text: ").strip()
        if not user_input:
            print("Please type some text or 'exit' to quit.")
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        label, conf = predict(user_input)
        label_str = "FAKE" if label == 1 else "REAL"
        if conf is not None:
            print(f"Prediction: {label_str}  |  Confidence: {conf:.2%}\n")
        else:
            print(f"Prediction: {label_str}\n")
