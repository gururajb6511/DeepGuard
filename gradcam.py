import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# -------------------------
# 1. Load trained model
# -------------------------

model = tf.keras.models.load_model("deepguard_model.keras")


# -------------------------
# 2. Get MobileNetV2
# -------------------------

base_model = model.layers[2]


# -------------------------
# 3. Select Grad-CAM layer
# -------------------------

last_conv_layer = base_model.get_layer("Conv_1")


# -------------------------
# 4. Create Grad-CAM model
# -------------------------

grad_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        last_conv_layer.output,
        base_model.output
    ]
)


# -------------------------
# 5. Load image
# -------------------------

image_path = "dataset/fake/00QKZTHTLF.jpg"

img = Image.open(image_path).convert("RGB")
img = img.resize((128, 128))

image_array = np.array(img) / 255.0

input_image = np.expand_dims(image_array, axis=0)


# -------------------------
# 6. Calculate feature maps
# -------------------------

with tf.GradientTape() as tape:

    conv_outputs, base_output = grad_model(input_image)

    x = model.layers[3](base_output)
    x = model.layers[4](x)
    predictions = model.layers[5](x)

    fake_score = predictions[:, 0]
print("FAKE probability:", float(fake_score[0]))

if fake_score[0] >= 0.5:
    print("Prediction: FAKE")
else:
    print("Prediction: REAL")


# -------------------------
# 7. Calculate gradients
# -------------------------

grads = tape.gradient(
    fake_score,
    conv_outputs
)


# -------------------------
# 8. Average gradients
# -------------------------

pooled_grads = tf.reduce_mean(
    grads,
    axis=(0, 1, 2)
)


# -------------------------
# 9. Create heatmap
# -------------------------

conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(
    conv_outputs * pooled_grads,
    axis=-1
)

heatmap = tf.maximum(
    heatmap,
    0
)

heatmap /= tf.reduce_max(heatmap) + 1e-8


# -------------------------
# 10. Display result
# -------------------------

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(image_array)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_array)
plt.imshow(
    heatmap,
    cmap="jet",
    alpha=0.5
)
plt.title("Grad-CAM")
plt.axis("off")

plt.tight_layout()
plt.show()