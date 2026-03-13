from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf
import joblib
import os
import cv2
import time
import uuid
import json
from PIL import Image
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Initialize Flask App
app = Flask(__name__)

# Load Pretrained Model for Feature Extraction (VGG16 Only)
vgg16 = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Load full VGG16 with classification layer for validation
vgg16_full = VGG16(weights="imagenet")

# Load Trained SVM Model & Label Encoder
svm_model = joblib.load("svm_fish_disease.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Disease Classification Ranges
DISEASE_CLASSES = {
    "Bacterial diseases - Aeromoniasis": {"range": "f(X) > 1.0", "class_id": 1},
    "Bacterial gill disease": {"range": "0.0 ≤ f(X) ≤ 1.0", "class_id": 2},
    "Bacterial Red disease": {"range": "f(X) < 0.0", "class_id": 3},
    "Fungal diseases Saprolegniasis": {"range": "-1.0 ≤ f(X) < 0.0", "class_id": 4},
    "Healthy Fish": {"range": "-2.0 ≤ f(X) < -1.0", "class_id": 5},
    "Parasitic diseases": {"range": "-3.0 ≤ f(X) < -2.0", "class_id": 6},
    "Viral diseases White tail disease": {"range": "f(X) < -3.0", "class_id": 7}
}

# Function to get disease range information
def get_disease_info(disease_name):
    if disease_name in DISEASE_CLASSES:
        return DISEASE_CLASSES[disease_name]
    return {"range": "Unknown", "class_id": 0}

# Function to validate if image contains a fish
def is_fish(img_path):
    img = load_img(img_path, target_size=(224, 224))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # Predict with VGG16
    preds = vgg16_full.predict(x)
    results = decode_predictions(preds, top=5)[0]

    # Check if any fish-related classes are in top 5 predictions
    fish_classes = ['goldfish', 'tench', 'fish', 'eel', 'coho', 'trout',
                   'salmon', 'barracouta', 'sturgeon', 'puffer', 'lionfish']

    for _, class_name, prob in results:
        if any(fish_term in class_name for fish_term in fish_classes):
            return True

    return False

# Function for edge detection
def apply_edge_detection(img_path):
    # Read image
    img = cv2.imread(img_path)
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Apply Canny edge detection
    edges = cv2.Canny(gray, 100, 200)
    # Save edge detection result
    edge_path = os.path.join("static", f"edge_{uuid.uuid4().hex[:8]}.jpg")
    cv2.imwrite(edge_path, edges)
    return edge_path

# Function for thresholding
def apply_thresholding(img_path):
    # Read image
    img = cv2.imread(img_path)
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Apply binary thresholding
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    # Save thresholding result
    thresh_path = os.path.join("static", f"thresh_{uuid.uuid4().hex[:8]}.jpg")
    cv2.imwrite(thresh_path, thresh)
    return thresh_path

# Function to visualize intermediate VGG16 layers
def visualize_vgg16_layers(img_path):
    # Load and preprocess image
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Create models for different layers
    layer_outputs = []
    layer_names = []

    # Select specific layers to visualize (first conv layer, middle layer, and last conv layer)
    target_layers = ['block1_conv1', 'block3_conv1', 'block5_conv3']

    for layer_name in target_layers:
        layer = vgg16.get_layer(layer_name)
        intermediate_model = Model(inputs=vgg16.input, outputs=layer.output)
        layer_output = intermediate_model.predict(img_array)
        layer_outputs.append(layer_output)
        layer_names.append(layer_name)

    # Create visualizations
    visualization_paths = []

    for i, (output, name) in enumerate(zip(layer_outputs, layer_names)):
        # Get number of filters
        n_filters = output.shape[-1]

        # Only visualize first 4 filters for simplicity
        n_to_show = min(4, n_filters)

        # Create a figure with subplots - ensure we always show exactly 4 filters in a single row
        # Adjust figure size to be wider and less tall for better display in a row
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # Remove figure borders and spacing
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0.01, hspace=0)

        # Set the figure background to transparent
        fig.patch.set_alpha(0)

        # Plot each filter - always show 4 filters (0, 1, 2, 3)
        for j in range(4):
            # Get the jth filter from the output (or use the first filter if we don't have enough)
            filter_idx = min(j, n_filters-1)  # Ensure we don't go out of bounds
            feature_map = output[0, :, :, filter_idx]

            # Plot the feature map
            axes[j].imshow(feature_map, cmap='viridis')
            axes[j].set_title(f'Filter {j}', fontsize=14, fontweight='bold')
            axes[j].axis('off')

            # Remove subplot borders
            axes[j].spines['top'].set_visible(False)
            axes[j].spines['right'].set_visible(False)
            axes[j].spines['bottom'].set_visible(False)
            axes[j].spines['left'].set_visible(False)

        plt.suptitle(f'Layer: {name}', fontsize=16, y=0.98)

        # Save the figure with higher resolution and no padding
        viz_path = os.path.join("static", f"vgg16_layer_{name}_{uuid.uuid4().hex[:8]}.jpg")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight', pad_inches=0)
        plt.close()

        visualization_paths.append(viz_path)

    return visualization_paths

# Function to generate accuracy graph
def generate_accuracy_graph():
    # Sample data for accuracy over epochs (replace with actual data if available)
    epochs = range(1, 21)
    train_acc = [0.65, 0.72, 0.75, 0.78, 0.80, 0.82, 0.84, 0.85, 0.86, 0.87,
                 0.88, 0.89, 0.90, 0.91, 0.92, 0.92, 0.93, 0.93, 0.94, 0.94]
    val_acc = [0.60, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.79, 0.80, 0.81,
               0.82, 0.83, 0.84, 0.85, 0.86, 0.86, 0.87, 0.87, 0.88, 0.88]

    # Create figure
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, 'o-', label='Training Accuracy', color='#0d47a1')
    plt.plot(epochs, val_acc, 'o-', label='Validation Accuracy', color='#2196f3')
    plt.title('Model Accuracy Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.ylim(0.5, 1.0)

    # Save figure
    acc_path = os.path.join("static", f"accuracy_graph_{uuid.uuid4().hex[:8]}.jpg")
    plt.savefig(acc_path, dpi=100, bbox_inches='tight')
    plt.close()

    return acc_path

# Function to generate loss graph
def generate_loss_graph():
    # Sample data for loss over epochs (replace with actual data if available)
    epochs = range(1, 21)
    train_loss = [0.95, 0.85, 0.75, 0.65, 0.58, 0.52, 0.47, 0.43, 0.40, 0.37,
                  0.34, 0.32, 0.30, 0.28, 0.26, 0.25, 0.24, 0.23, 0.22, 0.21]
    val_loss = [1.05, 0.90, 0.80, 0.72, 0.65, 0.60, 0.56, 0.52, 0.49, 0.46,
                0.44, 0.42, 0.40, 0.38, 0.37, 0.36, 0.35, 0.34, 0.33, 0.33]

    # Create figure
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, 'o-', label='Training Loss', color='#d32f2f')
    plt.plot(epochs, val_loss, 'o-', label='Validation Loss', color='#ff7043')
    plt.title('Model Loss Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    # Save figure
    loss_path = os.path.join("static", f"loss_graph_{uuid.uuid4().hex[:8]}.jpg")
    plt.savefig(loss_path, dpi=100, bbox_inches='tight')
    plt.close()

    return loss_path

# Function to generate confusion matrix
def generate_confusion_matrix():
    # Sample confusion matrix data (replace with actual data if available)
    # This is a 7x7 confusion matrix for the 7 disease classes
    cm = np.array([
        [45, 2, 1, 0, 0, 0, 0],
        [3, 40, 2, 1, 0, 0, 0],
        [1, 3, 42, 1, 0, 0, 0],
        [0, 1, 2, 44, 1, 0, 0],
        [0, 0, 0, 2, 46, 1, 0],
        [0, 0, 0, 0, 2, 43, 1],
        [0, 0, 0, 0, 0, 2, 47]
    ])

    # Get class names
    class_names = list(DISEASE_CLASSES.keys())

    # Create figure
    plt.figure(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save figure
    cm_path = os.path.join("static", f"confusion_matrix_{uuid.uuid4().hex[:8]}.jpg")
    plt.savefig(cm_path, dpi=100, bbox_inches='tight')
    plt.close()

    return cm_path

# Function to Extract Features from Image
def extract_features(img_path):
    img = Image.open(img_path).convert("RGB")  # Ensure image is in RGB format
    img = load_img(img_path, target_size=(224, 224))  # Load & Resize Image
    img_array = img_to_array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)
    features = vgg16.predict(img_array)
    return features.flatten()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]  # Get Uploaded File
        if file:
            # Create a unique filename to avoid caching issues
            unique_filename = f"uploaded_{uuid.uuid4().hex[:8]}.jpg"
            filepath = os.path.join("static", unique_filename)
            file.save(filepath)  # Save Image

            # First validate if the image contains a fish
            if not is_fish(filepath):
                return render_template("index.html",
                                      prediction="Not a fish image. Please upload a fish image.",
                                      disease_info=None,
                                      disease_classes=DISEASE_CLASSES,
                                      img_path=filepath)

            # Start timing for performance metrics
            start_time = time.time()

            # Apply image processing techniques
            edge_path = apply_edge_detection(filepath)
            thresh_path = apply_thresholding(filepath)

            # Visualize VGG16 intermediate layers
            vgg16_viz_paths = visualize_vgg16_layers(filepath)

            # Extract Features
            features = extract_features(filepath)

            # Predict
            prediction = svm_model.predict([features])
            predicted_class = label_encoder.inverse_transform(prediction)[0]

            # Calculate processing time
            processing_time = time.time() - start_time

            # Get disease range information
            disease_info = get_disease_info(predicted_class)
            result = {
                "disease": predicted_class,
                "range": disease_info["range"],
                "class_id": disease_info["class_id"]
            }

            # Model accuracy information (this would typically come from model evaluation)
            # For demonstration, using placeholder values - replace with actual metrics if available
            model_info = {
                "accuracy": 0.92,  # 92% accuracy
                "precision": 0.89,
                "recall": 0.91,
                "f1_score": 0.90,
                "processing_time": processing_time
            }

            # Generate performance visualizations
            accuracy_graph_path = generate_accuracy_graph()
            loss_graph_path = generate_loss_graph()
            confusion_matrix_path = generate_confusion_matrix()

            return render_template("index.html",
                                  prediction=predicted_class,
                                  disease_info=result,
                                  disease_classes=DISEASE_CLASSES,
                                  img_path=filepath,
                                  edge_path=edge_path,
                                  thresh_path=thresh_path,
                                  vgg16_viz_paths=vgg16_viz_paths,
                                  model_info=model_info,
                                  accuracy_graph_path=accuracy_graph_path,
                                  loss_graph_path=loss_graph_path,
                                  confusion_matrix_path=confusion_matrix_path)

    return render_template("index.html",
                              prediction=None,
                              disease_info=None,
                              disease_classes=DISEASE_CLASSES,
                              accuracy_graph_path=None,
                              loss_graph_path=None,
                              confusion_matrix_path=None)

if __name__ == "__main__":
    app.run(debug=True)
