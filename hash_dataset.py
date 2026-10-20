from pathlib import Path
from collections import defaultdict

import pandas as pd
import imagehash
from PIL import Image

root = Path("data/raw")
csv_path = root / "train.csv"
cache_path = root / "image_hashes.csv"

df = pd.read_csv(csv_path)

# Reuse the cache if it already contains every dataset filename.
if cache_path.exists():
    cached = pd.read_csv(cache_path)

    if (
        len(cached) == len(df)
        and cached["file_name"].is_unique
        and set(cached["file_name"]) == set(df["file_name"])
    ):
        print("Using the existing image-hash cache.")
        hashes_df = cached
    else:
        print("Existing cache is incomplete. Rebuilding it.")
        hashes_df = None
else:
    hashes_df = None

if hashes_df is None:
    records = []
    errors = []

    for count, (_, row) in enumerate(df.iterrows(), start=1):
        path = root / row["file_name"]

        try:
            with Image.open(path) as image:
                fingerprint = str(
                    imagehash.phash(image.convert("RGB"))
                )

            records.append({
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "phash": fingerprint,
            })

        except (OSError, ValueError) as error:
            errors.append((row["file_name"], str(error)))

        if count % 5000 == 0:
            print(f"Processed {count}/{len(df)} images")

    hashes_df = pd.DataFrame(records)
    hashes_df.to_csv(cache_path, index=False)

    print(f"\nSaved hash cache: {cache_path}")
    print("Successfully processed:", len(hashes_df))
    print("Errors:", len(errors))

    if errors:
        print("First 10 errors:")
        for filename, error in errors[:10]:
            print(filename, error)

# Find repeated perceptual hashes using the saved results.
groups = defaultdict(list)

for _, row in hashes_df.iterrows():
    groups[row["phash"]].append(
        (row["file_name"], int(row["label"]))
    )

print("\n========== REPEATED HASH GROUPS ==========")

group_number = 0

for fingerprint, files in groups.items():
    if len(files) > 1:
        group_number += 1
        print(f"\nGroup {group_number} | Hash: {fingerprint}")

        for filename, label in files:
            label_name = (
                "HUMAN-CREATED" if label == 0
                else "AI-GENERATED"
            )
            print(f"  {label_name}: {filename}")

print("\nTotal repeated groups:", group_number)
