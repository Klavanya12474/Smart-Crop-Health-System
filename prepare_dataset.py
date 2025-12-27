import os
import numpy as np
from PIL import Image
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Path to dataset
dataset_path = 'dataset'
image_size = (128, 128)

images = []
labels = []

print("🔍 Starting dataset preparation with RANDOM FOREST...")

# Folders to load
for main_folder in ['Train', 'Validation']:
    folder_path = os.path.join(dataset_path, main_folder)
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder missing: {folder_path}")
        continue

    for label_name in os.listdir(folder_path):
        label_path = os.path.join(folder_path, label_name)

        if not os.path.isdir(label_path):
            continue

        print(f"\n📂 Reading class: {label_name}")

        for file in os.listdir(label_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(label_path, file)
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize(image_size)
                    img_array = np.array(img) / 255.0

                    if img_array.shape != (128, 128, 3):
                        print(f"⚠️ Skipped (invalid shape): {img_path}")
                        continue

                    images.append(img_array.flatten())
                    labels.append(label_name)

                    print(f"✔️ Loaded: {img_path}")

                except Exception as e:
                    print(f"❌ Error loading: {img_path} -> {e}")

images = np.array(images)
labels = np.array(labels)

print("\n📊 Total images loaded:", len(images))
if len(images) == 0:
    print("❌ No images found. Check dataset folders!")
    exit()

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Train Model
print("\n🌲 Training Model (Random Forest)...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"\n🎯 Model Test Accuracy: {accuracy * 100:.2f}%")

# Save Model
model_path = 'leaf_model_rf.pkl'
with open(model_path, 'wb') as file:
    pickle.dump(model, file)

print(f"\n💾 Random Forest model saved as: {model_path}")
print("🎉 Training Complete!")
