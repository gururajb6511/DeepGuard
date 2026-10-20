from pathlib import Path

import pandas as pd
from PIL import Image

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
INPUT_CSV = ROOT / "data" / "audit" / "category_sample.csv"
OUTPUT_CSV = ROOT / "data" / "audit" / "category_review.csv"

# --------------------------------------------------
# 2. Image categories
# --------------------------------------------------

CATEGORIES = {
    "1": "person",
    "2": "food",
    "3": "nature",
    "4": "product",
    "5": "building",
    "6": "animal",
    "7": "illustration",
    "8": "document_text",
    "9": "other",
    "10": "uncertain",
}

# --------------------------------------------------
# 3. Load the sample and saved annotations
# --------------------------------------------------

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Sample CSV not found: {INPUT_CSV}"
    )

df = pd.read_csv(INPUT_CSV)

if OUTPUT_CSV.exists():
    saved = pd.read_csv(OUTPUT_CSV)

    required_columns = [
        "file_name",
        "category",
        "reviewed",
        "label_concern",
    ]

    if all(column in saved.columns for column in required_columns):
        saved = saved[required_columns]

        # Reuse annotations by matching image paths.
        df = df.drop(
            columns=["category", "reviewed", "label_concern"],
            errors="ignore",
        )

        df = df.merge(
            saved,
            on="file_name",
            how="left",
            validate="one_to_one",
        )

for column, default in [
    ("category", ""),
    ("reviewed", False),
    ("label_concern", ""),
]:
    if column not in df.columns:
        df[column] = default

df["category"] = df["category"].fillna("")
df["label_concern"] = df["label_concern"].fillna("")

df["reviewed"] = (
    df["reviewed"]
    .fillna(False)
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

# --------------------------------------------------
# 4. Save function
# --------------------------------------------------

def save_progress():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)


# --------------------------------------------------
# 5. Instructions
# --------------------------------------------------

print("\n" + "=" * 55)
print("          DEEPGUARD DATASET REVIEW")
print("=" * 55)

print("\nExisting dataset labels:")
print("0 = HUMAN-CREATED")
print("1 = AI-GENERATED")
print("These labels have not been independently verified.")

print("\nCategories:")

for number, category in CATEGORIES.items():
    print(f"{number:>2}. {category}")

print("\nLabel concern options:")
print("Enter = no specific concern")
print("1     = possible_mislabel")
print("2     = uncertain")

print("\nEnter q at either prompt to quit.")
print("Progress is saved after every completed image.")

# --------------------------------------------------
# 6. Review images
# --------------------------------------------------

try:
    while True:
        pending = df.index[~df["reviewed"]].tolist()

        if not pending:
            print("\nAll sampled images have been reviewed.")
            break

        index = pending[0]
        row = df.loc[index]

        image_path = DATA_DIR / str(row["file_name"])

        print("\n" + "-" * 55)
        print(f"Sample row: {index + 1}/{len(df)}")
        print(f"Image: {row['file_name']}")
        print(f"Existing dataset label: {int(row['label'])}")

        # Handle missing image files.
        if not image_path.is_file():
            print("WARNING: Image file is missing.")
            print("Skipping this image without changing its label.")
            df.at[index, "reviewed"] = True
            df.at[index, "category"] = "uncertain"
            df.at[index, "label_concern"] = "missing_file"
            save_progress()
            continue

        # Open the image.
        try:
            with Image.open(image_path) as image:
                image.convert("RGB").show()
        except Exception as error:
            print(f"Could not open image: {error}")
            continue

        # Ask for the image category.
        choice = input(
            "\nCategory number (1-10), or q to quit: "
        ).strip().lower()

        if choice == "q":
            print("Stopping review.")
            break

        if choice not in CATEGORIES:
            print("Invalid category. Enter a number from 1 to 10.")
            continue

        # Ask about possible label concerns.
        concern_choice = input(
            "Label concern (Enter=none, 1=possible mislabel, "
            "2=uncertain, q=quit): "
        ).strip().lower()

        if concern_choice == "q":
            print("Stopping without saving this unfinished image.")
            break

        if concern_choice not in ("", "1", "2"):
            print("Invalid concern. Please try this image again.")
            continue

        concerns = {
            "": "",
            "1": "possible_mislabel",
            "2": "uncertain",
        }

        # Record the annotation.
        df.at[index, "category"] = CATEGORIES[choice]
        df.at[index, "label_concern"] = concerns[concern_choice]
        df.at[index, "reviewed"] = True

        # Save immediately after every completed image.
        save_progress()

        print(f"Saved category: {CATEGORIES[choice]}")
        print(f"Annotations saved to: {OUTPUT_CSV}")

except KeyboardInterrupt:
    print("\nInterrupted by keyboard.")

finally:
    # Preserve all completed annotations when exiting.
    save_progress()

    reviewed_count = int(df["reviewed"].sum())

    print("\n" + "=" * 55)
    print("REVIEW SESSION ENDED")
    print(f"Reviewed images: {reviewed_count}/{len(df)}")
    print(f"Remaining images: {len(df) - reviewed_count}")
    print(f"Saved file: {OUTPUT_CSV}")
    print("=" * 55)
