from PIL import Image
import os

folders = ["dataset/real", "dataset/fake"]

total = 0
bad = 0

for folder in folders:
    print(f"\nChecking: {folder}")

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        total += 1

        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            bad += 1
            print("Bad image:", path)

print("\n-------------------------")
print("Total files:", total)
print("Bad files:", bad)
print("-------------------------")