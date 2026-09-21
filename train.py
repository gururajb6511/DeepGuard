import os
import numpy as np
from PIL import Image

from tensorflow import keras
from tensorflow.keras import layers


# -------------------------
# 1. Data Augmentation
# -------------------------

data_augmentation = keras.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.1),

    layers.RandomZoom(0.1)

])


# -------------------------
# 2. Load dataset
# -------------------------

real_path = "dataset/real"
fake_path = "dataset/fake"

IMG_SIZE = 128

X = []
y = []


# Load REAL images
for file in os.listdir(real_path):

    path = os.path.join(real_path, file)

    try:
        img = Image.open(path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))

        X.append(np.array(img))
        y.append(0)

    except:
        pass


# Load FAKE images
for file in os.listdir(fake_path):

    path = os.path.join(fake_path, file)

    try:
        img = Image.open(path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))

        X.append(np.array(img))
        y.append(1)

    except:
        pass


# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)


# Normalize pixel values
X = X / 255.0


print("Total images:", len(X))
print("Total labels:", len(y))


# -------------------------
# 3. Stratified train/test split
# -------------------------

np.random.seed(42)


# Find indexes of REAL and FAKE images
real_indices = np.where(y == 0)[0]
fake_indices = np.where(y == 1)[0]


# Shuffle both groups
np.random.shuffle(real_indices)
np.random.shuffle(fake_indices)


# Take 80% for training
real_split = int(len(real_indices) * 0.8)
fake_split = int(len(fake_indices) * 0.8)


real_train = real_indices[:real_split]
real_test = real_indices[real_split:]

fake_train = fake_indices[:fake_split]
fake_test = fake_indices[fake_split:]


# Combine REAL and FAKE indexes
train_indices = np.concatenate([real_train, fake_train])
test_indices = np.concatenate([real_test, fake_test])


# Shuffle final indexes
np.random.shuffle(train_indices)
np.random.shuffle(test_indices)


# Create training and testing data
X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]


print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# -------------------------
# 4. Create CNN
# -------------------------

model = keras.Sequential([

    layers.Input(shape=(128, 128, 3)),

    data_augmentation,

    layers.Conv2D(32, (3, 3), activation="relu"),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dense(1, activation="sigmoid")
])


# -------------------------
# 5. Compile CNN
# -------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# -------------------------
# 6. Train CNN
# -------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=16,
    validation_split=0.2
)


# -------------------------
# 7. Evaluate CNN
# -------------------------

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)


print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)