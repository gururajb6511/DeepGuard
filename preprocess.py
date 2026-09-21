from sklearn.model_selection import train_test_split
import os
import numpy as np
from PIL import Image

real_path = "dataset/real"
fake_path = "dataset/fake"

IMG_SIZE = 128

X = []
y = []

# Load real images
for file in os.listdir(real_path):
    path = os.path.join(real_path, file)

    try:
        img = Image.open(path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))

        X.append(img)
        y.append(0)

    except:
        pass

# Load fake images
for file in os.listdir(fake_path):
    path = os.path.join(fake_path, file)

    try:
        img = Image.open(path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))

        X.append(img)
        y.append(1)

    except:
        pass

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

# Normalize pixel values
X = X / 255.0

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Total images loaded:", len(X))
print("Total labels:", len(y))

print("X shape:", X.shape)
print("y shape:", y.shape)

print("First pixel:", X[0][0][0])