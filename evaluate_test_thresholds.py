from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SEED = 42
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
CSV_PATH = DATA_DIR / "train.csv"
MODEL_PATH = PROJECT_DIR / "deepguard_model_v2.keras"

print("Loading labeled dataset...")
df = pd.read_csv(CSV_PATH)

df["path"] = df["file_name"].apply(lambda x: str(DATA_DIR / x))
df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
df = df[df["path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)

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

print(f"Untouched test images: {len(test_df)}")
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    return image, label

ds = tf.data.Dataset.from_tensor_slices(
    (
        test_df["path"].to_numpy(),
        test_df["label"].to_numpy(dtype=np.float32),
    )
)

ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Predicting untouched test images...")
probabilities = model.predict(ds, verbose=1).ravel()
true_labels = test_df["label"].to_numpy()

print("\nThreshold comparison")
print("Threshold | Accuracy | Label-0 -> 1 | Label-1 -> 0 | Label-1 recall")

for threshold in [0.50, 0.55, 0.60, 0.65, 0.70]:
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(true_labels, predicted, labels=[0, 1])

    tn, fp, fn, tp = matrix.ravel()
    accuracy = accuracy_score(true_labels, predicted)
    label1_recall = tp / (tp + fn) if tp + fn else 0

    print(
        f"{threshold:9.2f} | {accuracy:8.4f} | "
        f"{fp:12d} | {fn:12d} | {label1_recall:13.4f}"
    )

print("\nNote: numeric label 1 is treated as the positive class.")
print("Confirm the dataset's label meanings before interpreting these")
print("errors specifically as REAL/FAKE false positives or false negatives.")
