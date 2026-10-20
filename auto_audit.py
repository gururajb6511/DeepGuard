from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
INPUT_CSV = ROOT / "data" / "audit" / "category_sample.csv"
OUTPUT_CSV = ROOT / "data" / "audit" / "category_review.csv"
MODEL_PATH = ROOT / "deepguard_model_v2.keras"

print("Loading models for automated audit...")
# 1. DeepGuard model
deepguard = tf.keras.models.load_model(MODEL_PATH)

# 2. Pretrained MobileNetV2 for ImageNet categorization
imagenet_model = tf.keras.applications.MobileNetV2(weights="imagenet")
decode_preds = tf.keras.applications.mobilenet_v2.decode_predictions

df = pd.read_csv(INPUT_CSV)
print(f"Auditing {len(df)} sample images...")

CATEGORIES = {
    "person": ["groom", "scuba_diver", "ballplayer", "jersey", "trench_coat", "kimono", "military_uniform", "suit", "wig", "mask"],
    "food": ["pizza", "cheeseburger", "hotdog", "bagel", "pretzel", "espresso", "ice_cream", "banana", "apple", "strawberry", "orange", "lemon", "corn", "broccoli", "cauliflower", "meat_loaf", "soup_bowl", "burrito", "carbonara"],
    "nature": ["alp", "volcano", "cliff", "promontory", "seashore", "lakeside", "sandbar", "valley", "coral_reef", "geyser"],
    "building": ["church", "castle", "barn", "palace", "monastery", "library", "cinema", "mosque", "lighthouse", "steel_arch_bridge", "suspension_bridge", "beacon", "dam", "triumphal_arch", "fountain"],
    "product": ["laptop", "desktop_computer", "cellular_telephone", "digital_clock", "analog_clock", "camera", "cup", "coffee_mug", "water_bottle", "wine_bottle", "beer_glass", "chair", "table", "car", "sports_car", "minivan", "convertible", "jeep", "limousine", "recreational_vehicle", "traffic_light"],
    "animal": ["dog", "cat", "bird", "lion", "tiger", "bear", "elephant", "zebra", "horse", "cow", "sheep", "monkey", "whale", "dolphin", "fish", "snake", "frog", "butterfly", "bee", "beetle"]
}

reviewed_categories = []
reviewed_concerns = []

# Process in batches
batch_size = 32
image_paths = [DATA_DIR / str(f) for f in df["file_name"]]

# Batch generator for ImageNet and DeepGuard
def preprocess_for_models(paths):
    imgs_128 = []
    imgs_224 = []
    valid_idx = []
    for i, p in enumerate(paths):
        try:
            with Image.open(p) as img:
                img_rgb = img.convert("RGB")
                # 128x128 for DeepGuard
                im128 = img_rgb.resize((128, 128))
                arr128 = np.asarray(im128, dtype=np.float32)
                arr128 = tf.keras.applications.mobilenet_v2.preprocess_input(arr128)
                imgs_128.append(arr128)

                # 224x224 for ImageNet
                im224 = img_rgb.resize((224, 224))
                arr224 = np.asarray(im224, dtype=np.float32)
                arr224 = tf.keras.applications.mobilenet_v2.preprocess_input(arr224)
                imgs_224.append(arr224)
                valid_idx.append(i)
        except Exception as e:
            pass
    return np.array(imgs_128), np.array(imgs_224), valid_idx

print("Running batch feature extraction and inference...")
deepguard_probs = []
imagenet_top_classes = []

for i in range(0, len(image_paths), batch_size):
    b_paths = image_paths[i:i+batch_size]
    b_128, b_224, v_idx = preprocess_for_models(b_paths)
    
    # DeepGuard inference
    preds_dg = deepguard.predict(b_128, verbose=0).ravel()
    deepguard_probs.extend(preds_dg)

    # ImageNet inference
    preds_im = imagenet_model.predict(b_224, verbose=0)
    decoded = decode_preds(preds_im, top=3)
    imagenet_top_classes.extend(decoded)

print("Mapping categories and flagging potential mislabels...")
for i, row in df.iterrows():
    orig_label = int(row["label"])
    ai_prob = deepguard_probs[i]
    top3 = imagenet_top_classes[i]

    # Determine domain category
    assigned_cat = "other"
    for _, class_name, score in top3:
        found = False
        c_lower = class_name.lower()
        for cat_name, keywords in CATEGORIES.items():
            if any(kw in c_lower for kw in keywords):
                assigned_cat = cat_name
                found = True
                break
        if found:
            break
    
    # If still other, check top class name heuristics
    top1 = top3[0][1].lower()
    if assigned_cat == "other":
        if any(w in top1 for w in ["person", "man", "woman", "groom", "cloak", "mask"]):
            assigned_cat = "person"
        elif any(w in top1 for w in ["pot", "pan", "bottle", "plate", "dish"]):
            assigned_cat = "food"
        elif any(w in top1 for w in ["tree", "plant", "flower", "water", "sea", "hill"]):
            assigned_cat = "nature"
        elif any(w in top1 for w in ["house", "wall", "roof", "bridge"]):
            assigned_cat = "building"
        elif any(w in top1 for w in ["device", "machine", "appliance", "tool", "container"]):
            assigned_cat = "product"
        elif any(w in top1 for w in ["bird", "insect", "fish", "dog", "cat", "animal"]):
            assigned_cat = "animal"
        else:
            assigned_cat = "illustration" if orig_label == 1 and top3[0][2] < 0.2 else "other"

    # Check label concern:
    # If original label is 0 (human), but model has >= 0.85 AI probability -> possible mislabel
    # If original label is 1 (AI), but model has <= 0.15 AI probability -> possible mislabel
    # If model is near boundary (0.45 - 0.55) -> uncertain
    concern = ""
    if orig_label == 0 and ai_prob >= 0.85:
        concern = "possible_mislabel"
    elif orig_label == 1 and ai_prob <= 0.15:
        concern = "possible_mislabel"
    elif 0.45 <= ai_prob <= 0.55:
        concern = "uncertain"

    reviewed_categories.append(assigned_cat)
    reviewed_concerns.append(concern)

# Update DataFrame
df["category"] = reviewed_categories
df["label_concern"] = reviewed_concerns
df["reviewed"] = True
df["model_ai_probability"] = [round(float(p), 4) for p in deepguard_probs]

# Ensure directory exists and save
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved complete review to {OUTPUT_CSV}")

# Summary
cat_counts = df["category"].value_counts()
concern_counts = df["label_concern"].value_counts()
print("\n--- AUDIT SUMMARY ---")
print("Categories distribution:")
print(cat_counts)
print("\nLabel concerns:")
print(concern_counts)

# Generate visual plot
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
cat_counts.plot(kind="bar", color="royalblue", edgecolor="black")
plt.title("Sample Category Distribution (N=600)")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.subplot(1, 2, 2)
df.groupby(["category", "label"])["file_name"].count().unstack().plot(
    kind="bar", stacked=True, ax=plt.gca(), color=["#4CAF50", "#FF5722"], edgecolor="black"
)
plt.title("Human (0) vs AI (1) by Category")
plt.xlabel("Category")
plt.legend(["0: Human", "1: AI"])
plt.xticks(rotation=45)

plt.tight_layout()
chart_path = ROOT / "data" / "audit" / "category_distribution.png"
plt.savefig(chart_path, dpi=200)
print(f"Saved audit chart to {chart_path}")
