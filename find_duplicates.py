from pathlib import Path
from collections import defaultdict
from hashlib import sha256

from PIL import Image, UnidentifiedImageError


DATASET_DIR = Path("dataset")
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def calculate_hash(image_path):
    """Calculate a fingerprint for the exact file contents."""
    hasher = sha256()

    with image_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def main():
    if not DATASET_DIR.exists():
        print(f"Dataset directory not found: {DATASET_DIR}")
        return

    hash_to_files = defaultdict(list)
    unreadable_files = []

    image_files = [
        path
        for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    ]

    print(f"Scanning {len(image_files)} image files...")

    for image_path in image_files:
        try:
            # Check that the file contains a readable image.
            with Image.open(image_path) as image:
                image.verify()

            # Hash the file so identical contents get the same fingerprint.
            file_hash = calculate_hash(image_path)
            hash_to_files[file_hash].append(image_path)

        except (OSError, ValueError, UnidentifiedImageError):
            unreadable_files.append(image_path)

    duplicate_groups = [
        files
        for files in hash_to_files.values()
        if len(files) > 1
    ]

    print(f"\nTotal image files: {len(image_files)}")
    print(f"Unreadable images: {len(unreadable_files)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")

    duplicate_file_count = sum(
        len(files) - 1 for files in duplicate_groups
    )
    print(f"Extra duplicate copies: {duplicate_file_count}")

    for group_number, files in enumerate(duplicate_groups, start=1):
        print(f"\nDuplicate group {group_number}:")
        for image_path in files:
            print(f"  {image_path}")

    if unreadable_files:
        print("\nUnreadable files:")
        for image_path in unreadable_files[:20]:
            print(f"  {image_path}")


if __name__ == "__main__":
    main()
