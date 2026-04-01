from flask import Flask, render_template, request
import numpy as np
import cv2
import joblib
import os
import uuid

app = Flask(__name__)

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

IMG_SIZE = 32

categories = [
    "The weather appears to be Cloudy \u2601\ufe0f. The sky is covered with clouds and sunlight may be limited.",
    "The weather appears to be Foggy \U0001f32b\ufe0f. Visibility may be low, so drive carefully.",
    "The weather appears to be Rainy \U0001f327\ufe0f. Don't forget to carry an umbrella.",
    "The weather appears to be Shiny \u2600\ufe0f. It's bright and clear outside - a great day to go out.",
    "The image looks like Sunrise \U0001f305. The sun is rising, creating a beautiful early morning sky."
]
categories2 = ["Cloudy", "Foggy", "Rainy", "Shiny", "Sunrise"]

model = joblib.load(os.path.join(BASE_DIR, "weather_model1.pkl"))

history = []

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html", history=history)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html", prediction="No file uploaded!", history=history)

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html", prediction="No file selected!", history=history)

    allowed = ('.png', '.jpg', '.jpeg', '.webp')
    if not file.filename.lower().endswith(allowed):
        return render_template("index.html",
                               prediction="Invalid file type! Please upload a PNG, JPG, or WEBP image.",
                               history=history)

    ext           = os.path.splitext(file.filename)[1].lower()
    safe_filename = f"upload_{uuid.uuid4().hex}{ext}"
    filepath      = os.path.join(UPLOAD_FOLDER, safe_filename)

    try:
        file.save(filepath)
    except PermissionError:
        return render_template("index.html",
                               prediction="Permission error saving file. Check static/uploads folder permissions.",
                               history=history)

    try:
        img = cv2.imread(filepath)

        if img is None:
            raise ValueError("Could not read image. Please upload a valid JPG/PNG file.")

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.flatten() / 255.0
        img = img.reshape(1, -1)

        pred_index = int(model.predict(img)[0])
        probs      = model.predict_proba(img)[0]
        confidence = round(float(np.max(probs)) * 100, 2)

        result = f"{categories[pred_index]} (Confidence: {confidence}%)"

        pred_probs = dict(zip(categories2, probs.tolist()))
        top5       = sorted(pred_probs.items(), key=lambda x: x[1], reverse=True)

        img_path = "static/uploads/" + safe_filename
        history.append({"img": img_path, "prediction": result})

        return render_template(
            "index.html",
            prediction=result,
            img_path=img_path,
            history=history,
            top5=top5
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}",
            history=history
        )


@app.route("/clear")
def clear():
    history.clear()
    return render_template("index.html", history=history)


if __name__ == "__main__":
    app.run(debug=True)