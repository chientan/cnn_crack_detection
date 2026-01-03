import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model

# Load model
model = load_model("Model_Last_Prediction.h5")

IMG_SIZE = 200

def predict_from_folder(index, folder_path, model):

    # 1. Get sorted image list
    img_list = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))
    ])

    if index >= len(img_list):
        raise ValueError(f"Index {index} out of range. Folder has only {len(img_list)} images.")

    # 2. Full image path
    img_path = os.path.join(folder_path, img_list[index])
    print("Using image:", img_path)

    # 3. Read image
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 4. Preprocess
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)) / 255.0
    img_input = np.expand_dims(img_resized, axis=0)

    # 5. Predict
    prob = model.predict(img_input)[0][0]

    predicted_label = "Positive - Cracked" if prob > 0.5 else "Negative - Non-Cracked"
    confidence = prob if prob > 0.5 else (1 - prob)

    # 6. ✅ VISUALIZATION
    plt.figure(figsize=(6,6))
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.title(f"Prediction: {predicted_label}\nConfidence: {confidence*100:.2f}%")
    plt.show()

    # 7. Print result
    print("Prediction:", predicted_label)
    print("Confidence:", f"{confidence*100:.2f}%")
