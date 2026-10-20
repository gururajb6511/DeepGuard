from pathlib import Path
from collections import Counter

from PIL import Image, UnidentifiedImageError


DATASET_DIR = Path("dataset")
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def audit_folder(folder):
    image_files = [
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
    ]

    dimensions = Counter()
    corrupted = []
    valid_images = 0

    for path in image_files:
        try:
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                dimensions[image.size] += 1

            valid_images += 1

        except (OSError, UnidentifiedImageError, ValueError):
            corrupted.append(str(path))

    print(f"\nFolder: {folder}")
    print(f"Images found: {len(image_files)}")
    print(f"Valid images: {valid_images}")
    print(f"Corrupted/unreadable images: {len(corrupted)}")

    print("Most common dimensions:")
    for size, count in dimensions.most_common(10):
        print(f"  {size[0]} x {size[1]}: {count} images")

    if corrupted:
        print("Examples of unreadable files:")
        for path in corrupted[:10]:
            print(f"  {path}")


def main():
    if not DATASET_DIR.exists():
        print(f"Dataset directory not found: {DATASET_DIR}")
        return

    for folder in sorted(DATASET_DIR.iterdir()):
        if folder.is_dir():
            audit_folder(folder)


if __name__ == "__main__":
    main()
