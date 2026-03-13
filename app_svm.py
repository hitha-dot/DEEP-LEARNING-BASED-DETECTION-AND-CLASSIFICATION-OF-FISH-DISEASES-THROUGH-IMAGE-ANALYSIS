from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf
import joblib
import os
import time
import psutil  # For memory usage
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import load_img, img_to_array

"""
Time Complexity Analysis:
- Feature Extraction using VGG16: O(1)
- Prediction using SVM Model: O(1)
Overall Time Complexity: O(1)

Space Complexity Analysis:
- Temporary arrays for image and features: O(1)
Overall Space Complexity: O(1)
"""

# Initialize Flask App
app = Flask(__name__)

# Load Pretrained Model for Feature Extraction (VGG16 Only)
vgg16 = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Load Trained SVM Model & Label Encoder
svm_model = joblib.load("svm_fish_disease.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Function to Extract Features from Image
def extract_features(img_path):
    img = load_img(img_path, target_size=(224, 224))  # Load & Resize Image
    img_array = img_to_array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)
    features = vgg16.predict(img_array)
    return features.flatten()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    img_path = None
    time_taken = None
    memory_used = None
    time_complexity = "O(1)"  # constant for this case
    space_complexity = "O(1)"  # constant for this case

    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join("static", "uploaded.jpg")
            file.save(filepath)

            start_time = time.time()

            # Memory before processing
            process = psutil.Process(os.getpid())
            memory_before = process.memory_info().rss

            features = extract_features(filepath)

            pred_encoded = svm_model.predict([features])
            predicted_class = label_encoder.inverse_transform(pred_encoded)[0]

            end_time = time.time()

            # Memory after processing
            memory_after = process.memory_info().rss
            memory_used = (memory_after - memory_before) / (1024 * 1024)  # Convert Bytes to MB

            time_taken = end_time - start_time

            prediction = predicted_class
            img_path = filepath

    return render_template("index1.html", prediction=prediction, img_path=img_path,
                           time_taken=time_taken, memory_used=memory_used,
                           time_complexity=time_complexity, space_complexity=space_complexity)

if __name__ == "__main__":
    app.run(debug=True)
