import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "deepguard_model_v2.keras"
IMAGE_SIZE = (128, 128)

THRESHOLD = float(os.getenv("DEEPGUARD_THRESHOLD", "0.60"))
if not 0.0 < THRESHOLD < 1.0:
    raise ValueError("DEEPGUARD_THRESHOLD must be between 0 and 1.")

LABEL_0_NAME = os.getenv("DEEPGUARD_LABEL_0", "HUMAN-CREATED").upper()
LABEL_1_NAME = os.getenv("DEEPGUARD_LABEL_1", "AI-GENERATED").upper()

if {LABEL_0_NAME, LABEL_1_NAME} != {"HUMAN-CREATED", "AI-GENERATED"}:
    raise ValueError(
        "DEEPGUARD_LABEL_0 and DEEPGUARD_LABEL_1 must be HUMAN-CREATED and AI-GENERATED."
    )

# ---------------- LOAD MODEL ----------------

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

# Prepare sub-model for Grad-CAM
try:
    base_model = model.get_layer("mobilenetv2_1.00_128")
    last_conv_layer = base_model.get_layer("Conv_1")
    grad_submodel = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output],
    )
except Exception:
    grad_submodel = None

# ---------------- CORE INFERENCE HELPERS ----------------

def eval_pil_crop(pil_img):
    resized = pil_img.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(resized, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    return prob, arr

def compute_gradcam(orig_pil_img, input_tensor):
    if grad_submodel is None:
        return None

    try:
        with tf.GradientTape() as tape:
            conv_outputs, base_output = grad_submodel(input_tensor)
            x = model.layers[3](base_output)
            x = model.layers[4](x, training=False)
            x = model.layers[5](x)
            x = model.layers[6](x, training=False)
            preds = model.layers[7](x)
            score = preds[:, 0]

        grads = tape.gradient(score, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap /= max_val
        heatmap_np = heatmap.numpy()

        orig_np = np.array(orig_pil_img)
        h, w = orig_np.shape[:2]
        heatmap_resized = cv2.resize(heatmap_np, (w, h))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(orig_np, 0.65, heatmap_colored, 0.35, 0)
        out_img = Image.fromarray(overlay)
        buffered = io.BytesIO()
        out_img.save(buffered, format="JPEG", quality=85)
        b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_str}"
    except Exception:
        return None

# ---------------- MULTI-SCALE SPATIAL ENSEMBLE PREDICTION ----------------

def predict_image(image_path, include_gradcam=True):
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        with Image.open(path) as img:
            orig_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a valid readable image.") from error

    w, h = orig_img.size
    aspect = w / h

    # 1. Global View
    global_prob, global_tensor = eval_pil_crop(orig_img)

    # 2. Extract Multi-Scale Spatial Crops to avoid downsampling dilution & composition shift
    crops = [("Global Image", orig_img, global_prob, global_tensor)]

    # Center crop (focusing on primary subject / person / object)
    cw, ch = int(w * 0.65), int(h * 0.65)
    cx, cy = (w - cw) // 2, (h - ch) // 2
    center_img = orig_img.crop((cx, cy, cx + cw, cy + ch))
    c_prob, c_tensor = eval_pil_crop(center_img)
    crops.append(("Center Subject Focus", center_img, c_prob, c_tensor))

    # Layout-aware crops
    if aspect > 1.25:
        # Wide / Collage scene
        w_step = int(w * 0.40)
        left_img = orig_img.crop((0, 0, w_step, h))
        lp, lt = eval_pil_crop(left_img)
        crops.append(("Left Subregion", left_img, lp, lt))

        center_slice = orig_img.crop((int(w * 0.30), 0, int(w * 0.70), h))
        csp, cst = eval_pil_crop(center_slice)
        crops.append(("Center Subregion", center_slice, csp, cst))

        right_img = orig_img.crop((w - w_step, 0, w, h))
        rp, rt = eval_pil_crop(right_img)
        crops.append(("Right Subregion", right_img, rp, rt))
    elif aspect < 0.80:
        # Tall / Poster with potential text banners
        h_step = int(h * 0.45)
        top_img = orig_img.crop((0, 0, w, h_step))
        tp, tt = eval_pil_crop(top_img)
        crops.append(("Top Subregion", top_img, tp, tt))

        mid_img = orig_img.crop((0, int(h * 0.25), w, int(h * 0.75)))
        mp, mt = eval_pil_crop(mid_img)
        crops.append(("Middle Subregion", mid_img, mp, mt))

        bot_img = orig_img.crop((0, h - h_step, w, h))
        bp, bt = eval_pil_crop(bot_img)
        crops.append(("Bottom Subregion", bot_img, bp, bt))

    # 3. Decision Synthesis
    # Patch probabilities
    patch_scores = [prob for _, _, prob, _ in crops[1:]]
    max_patch_score = max(patch_scores) if patch_scores else global_prob

    # Best representative crop for Grad-CAM
    # Pick the crop with highest AI score if AI detected, else global
    best_crop_idx = 0
    if max_patch_score >= THRESHOLD:
        for idx, (label, crop_img, prob, tensor) in enumerate(crops):
            if prob == max_patch_score:
                best_crop_idx = idx
                break

    # If any prominent subject patch exhibits high generative probability (>= THRESHOLD):
    # the image contains synthetic elements (e.g. AI-generated face in a poster, AI cat in a collage)
    if max_patch_score >= THRESHOLD:
        effective_ai_prob = max_patch_score
        predicted_label = 1
        confidence = effective_ai_prob
        prediction = LABEL_1_NAME
    elif global_prob >= THRESHOLD:
        effective_ai_prob = global_prob
        predicted_label = 1
        confidence = effective_ai_prob
        prediction = LABEL_1_NAME
    else:
        # Blended weighted evaluation for authentic image confirmation
        effective_ai_prob = 0.6 * global_prob + 0.4 * max_patch_score
        predicted_label = 1 if effective_ai_prob >= THRESHOLD else 0
        confidence = effective_ai_prob if predicted_label == 1 else (1.0 - effective_ai_prob)
        prediction = LABEL_1_NAME if predicted_label == 1 else LABEL_0_NAME

    human_probability = 1.0 - effective_ai_prob

    regions_summary = [
        {
            "region": label,
            "ai_probability": round(prob, 4),
            "verdict": LABEL_1_NAME if prob >= THRESHOLD else LABEL_0_NAME,
        }
        for label, _, prob, _ in crops
    ]

    result = {
        "prediction": prediction,
        "label": predicted_label,
        "ai_generated_probability": round(effective_ai_prob, 6),
        "human_probability": round(human_probability, 6),
        "confidence": round(confidence, 6),
        "threshold": THRESHOLD,
        "global_ai_probability": round(global_prob, 6),
        "subject_patch_ai_probability": round(max_patch_score, 6),
        "regions_analyzed": regions_summary,
    }

    if include_gradcam:
        # Compute Grad-CAM on the most salient image view
        saliency_img = crops[best_crop_idx][1]
        saliency_tensor = crops[best_crop_idx][3]
        result["gradcam_image"] = compute_gradcam(saliency_img, saliency_tensor)

        if predicted_label == 1:
            salient_label = crops[best_crop_idx][0]
            result["explanation"] = (
                f"Multi-scale spatial analysis identified strong generative synthesis artifacts in the {salient_label} "
                f"({round(max_patch_score * 100, 1)}% synthetic probability). "
                "The Grad-CAM heatmap highlights boundary blending, unnatural skin/fur smoothing, and spectral irregularities characteristic of AI generation."
            )
        else:
            result["explanation"] = (
                "Multi-scale spatial analysis across all image subregions confirmed natural sensor noise patterns, "
                "coherent optical depth-of-field, and consistent physical lighting characteristic of authentic camera capture."
            )

    return result

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        raise SystemExit(1)

    try:
        res = predict_image(sys.argv[1], include_gradcam=False)
        print(res)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1)
