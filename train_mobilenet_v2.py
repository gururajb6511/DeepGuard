import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
)
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# -------------------- CONFIGURATION --------------------

SEED = 42
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
CSV_PATH = DATA_DIR / "train.csv"
MODEL_PATH = PROJECT_DIR / "deepguard_model_v2.keras"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -------------------- LOAD DATA --------------------

print("Loading dataset...")

df = pd.read_csv(CSV_PATH)

required_columns = {"file_name", "label"}
if not required_columns.issubset(df.columns):
    raise ValueError(
        f"train.csv must contain columns {required_columns}. "
        f"Found: {list(df.columns)}"
    )

df["path"] = df["file_name"].apply(lambda x: str(DATA_DIR / x))
df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Expected binary labels 0 and 1.")

# Ignore missing files instead of crashing during training.
existing = df["path"].apply(os.path.isfile)
missing_count = int((~existing).sum())

if missing_count:
    print(f"Warning: skipping {missing_count} missing image files.")

df = df[existing].reset_index(drop=True)

print(f"Images available: {len(df)}")
print("Label counts:")
print(df["label"].value_counts().sort_index())

if df["label"].nunique() != 2:
    raise ValueError("Both classes (0 and 1) must be present.")

# IMPORTANT:
# This model predicts the dataset's numeric labels (0 or 1).
# Confirm which label represents REAL and which represents FAKE
# from the dataset documentation before interpreting predictions.

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"],
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"],
)

print(f"Training images:   {len(train_df)}")
print(f"Validation images: {len(val_df)}")
print(f"Evaluation images: {len(test_df)}")


# -------------------- IMAGE PIPELINE --------------------

def load_image(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)

    label = tf.cast(label, tf.float32)
    return image, label


def create_dataset(frame, training=False):
    paths = frame["path"].to_numpy()
    labels = frame["label"].to_numpy(dtype=np.float32)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(frame), 10000),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

# -------------------- BUILD MODEL --------------------

print("Building MobileNetV2 model...")

base_model = MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

augmentation = models.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
    ],
    name="augmentation",
)

inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
x = augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.30)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.20)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ],
)

model.summary()

# -------------------- TRAINING --------------------

callbacks = [
    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),
]

print("Starting training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# Save the final in-memory model too.
model.save(MODEL_PATH)
print(f"Model saved to: {MODEL_PATH}")

# -------------------- EVALUATION --------------------

print("\nEvaluating model on held-out evaluation images...")

probabilities = model.predict(test_ds, verbose=1).ravel()
true_labels = test_df["label"].to_numpy()
predicted_labels = (probabilities >= 0.5).astype(int)

print("\nAccuracy:", round(accuracy_score(true_labels, predicted_labels), 4))
print("\nClassification report:")
print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        zero_division=0,
    )
)

print("Confusion matrix:")
print(confusion_matrix(true_labels, predicted_labels, labels=[0, 1]))

try:
    print(
        "ROC-AUC:",
        round(roc_auc_score(true_labels, probabilities), 4),
    )
except ValueError:
    print("ROC-AUC could not be calculated.")

# -------------------- SAVE RESULTS --------------------

PROJECT_DIR.joinpath("training_history.png").touch(exist_ok=True)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(PROJECT_DIR / "training_history.png", dpi=150)
plt.close()

display = ConfusionMatrixDisplay.from_predictions(
    true_labels,
    predicted_labels,
    labels=[0, 1],
    display_labels=["Label 0", "Label 1"],
    cmap="Blues",
)
display.ax_.set_title("DeepGuard Confusion Matrix")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "confusion_matrix.png", dpi=150)
plt.close()

print("\nTraining and evaluation completed.")
print("Saved:")
print(" - deepguard_model_v2.keras")
print(" - training_history.png")
print(" - confusion_matrix.png")
