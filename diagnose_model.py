from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix, classification_report


MODEL_PATH = "deepguard_model_v2.keras"
IMAGE_SIZE = (128, 128)
MAX_IMAGES_PER_CLASS = 100

real_dir = Path("dataset/real")
fake_dir = Path("dataset/fake")

model = tf.keras.models.load_model(MODEL_PATH)


def load_image(path):
    """Load and preprocess one image exactly as inference does."""

    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(IMAGE_SIZE)
            array = np.asarray(image, dtype=np.float32)

    except (OSError, UnidentifiedImageError):
        return None

    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    return array


images = []
labels = []

for folder, label in [(real_dir, 0), (fake_dir, 1)]:
    files = sorted(
        path for path in folder.iterdir()
        if path.is_file()
    )[:MAX_IMAGES_PER_CLASS]

    loaded = 0

    for path in files:
        image = load_image(path)

        if image is not None:
            images.append(image)
            labels.append(label)
            loaded += 1

    print(f"{folder}: loaded {loaded} images")


X = np.asarray(images, dtype=np.float32)
y_true = np.asarray(labels, dtype=np.int32)

scores = model.predict(X, verbose=0).reshape(-1)
y_pred = (scores >= 0.5).astype(np.int32)

print("\nConfusion matrix (rows=actual, columns=predicted):")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)

real_mask = y_true == 0

if real_mask.any():
    false_positive_rate = np.mean(y_pred[real_mask] == 1)
    print(f"False-positive rate on selected REAL images: {false_positive_rate:.2%}")

print("\nExample REAL image scores:")
real_indices = np.flatnonzero(real_mask)

for index in real_indices[:10]:
    print(f"Actual REAL | fake score: {scores[index]:.4f} | predicted: "
          f"{'FAKE' if y_pred[index] == 1 else 'REAL'}")

print("\nExample FAKE image scores:")
fake_indices = np.flatnonzero(y_true == 1)

for index in fake_indices[:10]:
    print(f"Actual FAKE | fake score: {scores[index]:.4f} | predicted: "
          f"{'FAKE' if y_pred[index] == 1 else 'REAL'}")
