import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.svm import LinearSVR
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Paths
dataset_path =r"C:\Users\Hitha B M\OneDrive\Desktop\final_yearrr\datasets\fish_disease\Freshwater Fish Disease Aquaculture in south asia"
train_img_dir = os.path.join(dataset_path, "Train")  # Training images directory

X, y = [], []

# Load Pretrained Model (VGG16 Only)
vgg16 = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Feature Extraction Function (Using Only VGG16)
def extract_features(model, img_path):
    try:
        img = load_img(img_path, target_size=(224, 224))  # Load & Resize Image
        img_array = img_to_array(img) / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)
        features = model.predict(img_array)
        return features.flatten()
    except Exception as e:
        print(f"❌ Error processing image {img_path}: {e}")
        return None

# Read Images from Train Folder
for class_name in os.listdir(train_img_dir):  # Each folder is a class
    class_path = os.path.join(train_img_dir, class_name)

    if os.path.isdir(class_path):  # Ensure it's a folder
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)

            if os.path.exists(img_path):  # Ensure file exists
                vgg_features = extract_features(vgg16, img_path)

                if vgg_features is not None:
                    X.append(vgg_features)  # Use only VGG16 features
                    y.append(class_name)  # Folder name as label

# Convert to NumPy Arrays
X = np.array(X)
y = np.array(y)

# Ensure X and y are not empty
if len(X) == 0 or len(y) == 0:
    raise ValueError("❌ ERROR: No images were processed. Check dataset paths.")

# Encode Labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Disease Classes with Target Decision Function Values
DISEASE_CLASSES = {
    "Bacterial diseases - Aeromoniasis": {"range": "f(X) > 1.0", "target": 2.0, "class_id": 1},
    "Bacterial gill disease": {"range": "0.0 ≤ f(X) ≤ 1.0", "target": 0.5, "class_id": 2},
    "Bacterial Red disease": {"range": "f(X) < 0.0", "target": -0.2, "class_id": 3},
    "Fungal diseases Saprolegniasis": {"range": "-1.0 ≤ f(X) < 0.0", "target": -0.5, "class_id": 4},
    "Healthy Fish": {"range": "-2.0 ≤ f(X) < -1.0", "target": -1.5, "class_id": 5},
    "Parasitic diseases": {"range": "-3.0 ≤ f(X) < -2.0", "target": -2.5, "class_id": 6},
    "Viral diseases White tail disease": {"range": "f(X) < -3.0", "target": -3.5, "class_id": 7}
}

# Create mapping from class_name to regression target
class_to_target = {name: values["target"] for name, values in DISEASE_CLASSES.items()}

# Replace encoded labels with regression targets using inverse_transform
y_targets = np.array([class_to_target[label_encoder.inverse_transform([label])[0]] for label in y_encoded])

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y_targets, test_size=0.2, random_state=42)

# Train SVR model with the float target values
svm_model = LinearSVR()
svm_model.fit(X_train, y_train)

# Save Model & Label Encoder
joblib.dump(svm_model, "svm_fish_disease.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("✅ Model training complete and saved!")