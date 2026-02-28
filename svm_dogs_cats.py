import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
DATA_DIR = r"dataset\train"
IMG_SIZE = 64
data = []
labels = []
original_images = []   # Store original images for clear display
print("Loading images...")
for img in os.listdir(DATA_DIR):
    img_path = os.path.join(DATA_DIR, img)
    try:
        image = cv2.imread(img_path)
        # Save original image (for clear output)
        original_images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # Process image for model
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        data.append(resized.flatten())
        if "cat" in img.lower():
            labels.append(0)
        else:
            labels.append(1)
    except:
        pass
data = np.array(data)
labels = np.array(labels)
print("Total Images Loaded:", len(data))
X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
    data, labels, original_images, test_size=0.3, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Training SVM...")
model = SVC(kernel='rbf', C=1, gamma='scale')
model.fit(X_train, y_train)
print("Training Completed!")
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))
print("\nShowing Clear Test Images with Predictions...\n")
for i in range(len(X_test)):
    prediction = model.predict([X_test[i]])
    predicted_label = "Cat" if prediction[0] == 0 else "Dog"
    actual_label = "Cat" if y_test[i] == 0 else "Dog"
    plt.figure(figsize=(6,6))
    plt.imshow(img_test[i])   # Show original color image
    plt.title(f"Predicted: {predicted_label} | Actual: {actual_label}", fontsize=12)
    plt.axis("off")
    plt.show()
joblib.dump(model, "svm_dogs_cats_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel and scaler saved successfully!")