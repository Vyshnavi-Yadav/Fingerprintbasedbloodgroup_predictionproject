from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg","bmp","jfif"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load trained CNN model
model = load_model("model/blood_group_model.h5")

# Blood group mapping
blood_group_mapping = {
    0: "A-", 1: "A+", 2: "AB-", 3: "AB+",
    4: "B-", 5: "B+", 6: "O-", 7: "O+"
}

# Image preprocessing function
def preprocess_image(image_path):
    image_size = (128, 128)
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.resize(image, image_size) / 255.0
    return np.expand_dims(image, axis=0)

# Allow only specific file types
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Home route
@app.route("/")
def index():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"})
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        
        image = preprocess_image(filepath)
        if image is None:
            return jsonify({"error": "Invalid image format"})
        
        prediction = np.argmax(model.predict(image))
        blood_group = blood_group_mapping[prediction]

        return jsonify({"blood_group": blood_group})

    return jsonify({"error": "Invalid file format"})

if __name__ == "__main__":
    app.run(debug=True)
