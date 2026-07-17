from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "models", "vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    email_text = request.form.get("email_text", "")

    if not email_text.strip():
        return render_template(
            "index.html",
            prediction=None,
            confidence=0,
            email_text=""
        )

    text = vectorizer.transform([email_text])
    pred = model.predict(text)[0]

    confidence = 95
    if hasattr(model, "predict_proba"):
        confidence = round(max(model.predict_proba(text)[0]) * 100, 2)

    result = "Spam" if pred == 1 else "Not Spam"

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        email_text=email_text
    )

if __name__ == "__main__":
    app.run(debug=True)
