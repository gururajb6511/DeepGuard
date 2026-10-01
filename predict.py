
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError
from pathlib import Path


# 1. Load the trained model once
model = tf.keras.models.load_model("deepguard_model.keras")


# 2. Create the prediction function
def predict_image(image_path):

    path = Path(image_path)

    # Check whether the file exists
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    # Open and validate the image
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize((128, 128))
            image_array = np.array(img, dtype=np.float32) / 255.0

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The file is not a valid readable image.") from error

    # Add the batch dimension
    input_image = np.expand_dims(image_array, axis=0)

    # Predict the FAKE probability
    prediction = float(
        model.predict(input_image, verbose=0)[0][0]
    )

    # Determine the predicted label
    if prediction >= 0.5:
        label = "FAKE"
        confidence = prediction
    else:
        label = "REAL"
        confidence = 1 - prediction

    return {
        "prediction": label,
        "fake_probability": prediction,
        "confidence": confidence
    }


# 3. Test the function
if __name__ == "__main__":
    result = predict_image("dataset/fake/00QKZTHTLF.jpg")
    print(result)