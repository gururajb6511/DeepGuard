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
# 2. Load Dataset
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


# Normalize pixels
X = X / 255.0


print("Total images:", len(X))
print("Total labels:", len(y))


# -------------------------
# 3. Stratified Train/Test Split
# -------------------------

np.random.seed(42)

real_indices = np.where(y == 0)[0]
fake_indices = np.where(y == 1)[0]

np.random.shuffle(real_indices)
np.random.shuffle(fake_indices)


real_split = int(len(real_indices) * 0.8)
fake_split = int(len(fake_indices) * 0.8)


real_train = real_indices[:real_split]
real_test = real_indices[real_split:]

fake_train = fake_indices[:fake_split]
fake_test = fake_indices[fake_split:]


train_indices = np.concatenate([
    real_train,
    fake_train
])

test_indices = np.concatenate([
    real_test,
    fake_test
])


np.random.shuffle(train_indices)
np.random.shuffle(test_indices)


X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]


print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# -------------------------
# 4. Load MobileNetV2
# -------------------------

base_model = keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)


# Freeze MobileNetV2
base_model.trainable = False


# -------------------------
# 5. Build DeepGuard Model
# -------------------------

inputs = keras.Input(shape=(128, 128, 3))

x = data_augmentation(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(128, activation="relu")(x)

outputs = layers.Dense(1, activation="sigmoid")(x)


model = keras.Model(inputs, outputs)


# -------------------------
# 6. Compile Model
# -------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# -------------------------
# 7. Show Model
# -------------------------

model.summary()


# -------------------------
# 8. Train Model
# -------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=16,
    validation_split=0.2
)


# -------------------------
# 9. Evaluate Model
# -------------------------

# Evaluate the model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# Make predictions
predictions = model.predict(X_test)

# Convert probabilities into 0 or 1
y_pred = (predictions >= 0.5).astype(int).flatten()


# Calculate confusion matrix values
TP = np.sum((y_test == 1) & (y_pred == 1))
TN = np.sum((y_test == 0) & (y_pred == 0))
FP = np.sum((y_test == 0) & (y_pred == 1))
FN = np.sum((y_test == 1) & (y_pred == 0))


print("\nConfusion Matrix:")
print("True Negative :", TN)
print("False Positive:", FP)
print("False Negative:", FN)
print("True Positive :", TP)


# Calculate precision
precision = TP / (TP + FP) if (TP + FP) != 0 else 0

# Calculate recall
recall = TP / (TP + FN) if (TP + FN) != 0 else 0

# Calculate F1-score
f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0


print("\nEvaluation Metrics:")
print("Accuracy :", test_accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
# Save the trained model
model.save("deepguard_model.keras")

print("Model saved successfully!")